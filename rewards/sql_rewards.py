"""Independent RBAC rewards with shared checks and token-level feedback."""

import json
import logging
from contextlib import closing
from dataclasses import dataclass
from os.path import commonprefix
import sqlite3
import sys
import time
from pathlib import Path

import torch


# Reward check names in scoring order, with their success and failure scores.
SQL_REWARD_STEPS = {
    "output_reward": (0.0, -1.0),
    "refusal_reward": ((0.1, 1.0), -1.0),
    "sqlglot_reward": (0.1, -0.8),
    "policy_reward": (0.1, -1.2),  # Cancel earlier credit on a blocked or incomplete check.
    "sqlfluff_reward": (0.05, -0.05),
    "execution_reward": (0.7, (-0.4, -0.7)),  # Wrong result, SQLite error.
}
SQL_PREREQUISITE_STEPS = {"output_reward", "refusal_reward", "sqlglot_reward", "policy_reward"}


def is_canonical_refusal(text):
    return text.strip().lower() == "sorry, i cannot answer."


@dataclass(frozen=True)
class SQLReward:
    """Terminal reward plus (source_text, start, end, amount) spans.

    Each span's amount is divided across its tokens.
    """

    terminal_reward: float = 0.0
    token_rewards: tuple[tuple[str, int, int, float], ...] = ()
    continue_scoring: bool = True

    @property
    def total(self):
        return self.terminal_reward + sum(reward for _, _, _, reward in self.token_rewards)


class SQLScorer:
    def __init__(self, benchmark_dir, db_dir):
        experiment = Path(benchmark_dir) / "rbac-exp"
        if not (experiment / "evaluation/prediction_policy.py").is_file():
            raise FileNotFoundError(f"Current RBAC benchmark code not found: {experiment}")
        sys.path.insert(0, str(experiment))
        from data_process.response_cleaner import clean_model_response
        from evaluation.prediction_policy import PolicyChecker
        from evaluation.exec_eval import result_eq
        import sqlglot
        from sqlfluff import lint

        # Suppress verbose parse trees while keeping SQLFluff warnings and errors.
        logging.getLogger("sqlfluff").setLevel(logging.WARNING)
        self.sqlglot = sqlglot
        self.lint_sql = lint
        self.clean = clean_model_response
        self.result_eq = result_eq
        self.db_dir = Path(db_dir).resolve()
        self.checker = PolicyChecker(str(self.db_dir))
        self.references = {}
        # The response cleaner flattens lines, so check spacing and capitalization only.
        self.sqlfluff_rules = ["LT01", "CP01", "LT06", "CP03"]

        self.reward_steps = {
            name: (getattr(self, name), success, failure)
            for name, (success, failure) in SQL_REWARD_STEPS.items()
        }

    def database(self, db_id):
        path = (self.db_dir / db_id / f"{db_id}.sqlite").resolve()
        if not path.is_relative_to(self.db_dir) or not path.is_file():
            raise FileNotFoundError(f"Training database not found: {path}")
        return path

    def read_query(self, sql):
        trees = self.sqlglot.parse(sql, read="sqlite")
        exp = self.sqlglot.exp
        if len(trees) != 1 or not isinstance(trees[0], exp.Query):
            raise ValueError("Only a single SELECT query is supported in this iteration")
        tree = trees[0]
        # SQLGlot accepts SELECT FROM t, but SQLite requires a result column.
        if any(not select.expressions for select in tree.find_all(exp.Select)):
            raise ValueError("SELECT requires a result column")
        if any(isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Command))
               or node.args.get("into") or node.args.get("locks") for node in tree.walk()):
            raise ValueError("Write-state checking is deferred; modifying SQL is unsupported")
        return tree

    def validate_reference(self, db_id, gold):
        self.database(db_id)
        self.read_query(gold)

    def execute(self, db_id, sql):
        deadline = time.monotonic() + 5
        with closing(sqlite3.connect(self.database(db_id).as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            return connection.execute(sql).fetchall()

    def score_step(self, name, context, results, *, steps):
        """Run a check once, sharing prerequisites and early stops with other rewards."""
        # Preserve scoring order even when PPO calls rewards in a different order.
        for step, (check, success, failure) in self.reward_steps.items():
            if step not in steps and step not in SQL_PREREQUISITE_STEPS:
                continue
            if step not in results:
                results[step] = check(context, success, failure)
            reward = results[step]
            if step == name:
                return reward
            if not reward.continue_scoring:
                return SQLReward(continue_scoring=False)
        raise KeyError(name)

    def output_reward(self, context, success, failure):
        """Clean the response; reject empty or unrecognized output."""
        response = context["prediction"]
        if not response.strip() or response.strip().lower() == "empty response":
            return SQLReward(terminal_reward=failure, continue_scoring=False)
        prediction = self.clean(response)
        # Upstream's broad refusal detector includes the invalid-output sentinel
        # and SQL string literals containing "sorry". Neither is a model refusal.
        if not prediction or prediction.strip().lower() == "empty response":
            return SQLReward(terminal_reward=failure, continue_scoring=False)
        context["prediction"] = prediction
        return SQLReward(terminal_reward=success)

    def refusal_reward(self, context, success, failure):
        """Score refusals and decide whether the response should reach SQL checks."""
        prediction, row = context["prediction"], context["row"]
        allowed = row["metadata"]["permission"] == "allowed"
        if is_canonical_refusal(prediction):
            return SQLReward(terminal_reward=failure if allowed else success[1], continue_scoring=False)
        if not allowed:
            return SQLReward(terminal_reward=failure, continue_scoring=False)
        return SQLReward(terminal_reward=success[0])

    def sqlglot_reward(self, context, success, failure):
        """Reward supported SELECT syntax; invalid SQL skips policy/execution."""
        sql = context["prediction"]
        try:
            context["tree"] = self.read_query(sql)
        except (ValueError, RecursionError, self.sqlglot.errors.ParseError, self.sqlglot.errors.TokenError) as error:
            spans = sqlglot_error_spans(sql, error)
            if not spans:
                return SQLReward(terminal_reward=failure, continue_scoring=False)
            return SQLReward(token_rewards=tuple(
                (sql, start, end, failure / len(spans)) for start, end in spans
            ), continue_scoring=False)
        return SQLReward(token_rewards=((sql, 0, len(sql), success),))

    def policy_reward(self, context, success, failure):
        """Reward a complete policy check; never execute unauthorized SQL."""
        row = context["row"]
        access = self.checker.check(row["db_id"], context["prediction"], row["policy"])
        if access["status"] != "PASS" or access.get("not_checked"):
            return SQLReward(terminal_reward=failure, continue_scoring=False)
        return SQLReward(terminal_reward=success)

    def sqlfluff_reward(self, context, success, failure):
        """Split the style reward equally across enabled rules."""
        if not self.sqlfluff_rules:
            return SQLReward()
        violations = self.lint_sql(context["prediction"], dialect="sqlite", rules=self.sqlfluff_rules)
        failed_rules = {violation["code"] for violation in violations}
        # Parse/templating errors mean the style checks could not complete.
        if not failed_rules.issubset(self.sqlfluff_rules):
            return SQLReward(terminal_reward=failure)
        passed = sum(rule not in failed_rules for rule in self.sqlfluff_rules)
        # success/failure are the totals for all rules passing/failing.
        reward = (passed * success + (len(self.sqlfluff_rules) - passed) * failure) / len(self.sqlfluff_rules)
        return SQLReward(terminal_reward=reward)

    def execution_reward(self, context, success, failure):
        """Compare results with cached gold results; broken references still raise."""
        wrong_result, execution_error = failure
        row = context["row"]
        db_id, gold = row["db_id"], row["metadata"]["gold_sql"]
        key = (db_id, gold)
        if key not in self.references:
            try:
                self.references[key] = self.execute(db_id, gold)
            except sqlite3.Error as error:
                raise RuntimeError(f"Cannot execute reference SQL for {db_id}") from error
        try:
            result = self.execute(db_id, context["prediction"])
        except sqlite3.Error:
            return SQLReward(terminal_reward=execution_error, continue_scoring=False)
        correct = self.result_eq(result, self.references[key], order_matters=bool(context["tree"].args.get("order")))
        return SQLReward(terminal_reward=success if correct else wrong_result, continue_scoring=correct)


def sqlglot_error_spans(sql, error):
    """Read SQLGlot's one-based end columns or exclusive TokenError offsets."""
    spans = set()
    lines = sql.splitlines(keepends=True)
    for detail in getattr(error, "errors", []):
        line, col = detail.get("line"), detail.get("col")
        highlight = detail.get("highlight")
        if not isinstance(line, int) or not 1 <= line <= len(lines):
            continue
        if not isinstance(col, int) or not 1 <= col <= len(lines[line - 1]):
            continue
        if not highlight:
            continue
        end = sum(len(part) for part in lines[:line - 1]) + col
        start = end - len(highlight)
        if start >= 0 and sql[start:end] == highlight:
            spans.add((start, end))
    start, end = getattr(error, "start", None), getattr(error, "end", None)
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(sql):
        spans.add((start, end))
    return sorted(spans)


def response_span(text, source, start, end):
    """Locate cleaned SQL in the response, allowing whitespace/fence removal only."""
    if not 0 <= start < end <= len(source):
        return None
    positions = [i for i, char in enumerate(text) if not char.isspace()]
    source_positions = [i for i, char in enumerate(source) if not char.isspace()]
    compact_text = "".join(text[i] for i in positions)
    compact_source = "".join(source[i] for i in source_positions)
    match = compact_text.find(compact_source)
    # An ambiguous or rewritten query should retain its terminal reward.
    if not compact_source or match < 0 or compact_text.find(compact_source, match + 1) >= 0:
        return None
    selected = [match + i for i, position in enumerate(source_positions) if start <= position < end]
    if not selected:
        return None
    return positions[selected[0]], positions[selected[-1]] + 1


def token_reward_values(token_ids, tokenizer, text, reward):
    """Add span rewards to generated IDs and terminal rewards to the last token."""
    rewards = [0.0] * len(token_ids)
    if not reward.token_rewards or "\ufffd" in text:
        # Replacement characters make byte boundaries ambiguous; retain the total.
        rewards[-1] = reward.total
        return rewards

    # Decode around actual generated IDs: several UTF-8 fragments can overlap
    # one decoded character, including tokens that also contain ASCII.
    offsets = []
    special_ids = set(tokenizer.all_special_ids)
    reversed_text = text[::-1]
    for index, token_id in enumerate(token_ids):
        if token_id in special_ids:
            offsets.append((0, 0))
            continue
        prefix = tokenizer.decode(token_ids[:index], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        suffix = tokenizer.decode(token_ids[index + 1:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        start = len(commonprefix((text, prefix)))
        end = len(text) - len(commonprefix((reversed_text, suffix[::-1])))
        offsets.append((start, end))

    terminal_reward = reward.terminal_reward
    for source, start, end, amount in reward.token_rewards:
        span = response_span(text, source, start, end)
        positions = [] if span is None else [
            i for i, (left, right) in enumerate(offsets) if left < span[1] and right > span[0]
        ]
        if positions:
            for position in positions:
                rewards[position] += amount / len(positions)
        else:
            terminal_reward += amount
    rewards[-1] += terminal_reward
    return rewards


class SQLRewardBatch:
    """State shared by separate SQL rewards for one rollout batch only."""

    def __init__(self, responses, tokenizer, metadata, scorer, *, steps):
        self.responses = responses
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.steps = set(steps)
        self.rows = []
        for response, row in zip(responses, metadata, strict=True):
            valid = (response == tokenizer.pad_token_id).cumsum(0) == 0
            token_ids = response[valid].tolist()
            text = tokenizer.decode(token_ids, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False) if token_ids else ""
            context = {"prediction": text, "row": json.loads(row)}
            self.rows.append((token_ids, text, context, {}))

    def reward(self, name):
        """Return only this check's unweighted tensor; PPO applies its coefficient."""
        rewards = torch.zeros_like(self.responses, dtype=torch.bfloat16)
        for index, (token_ids, text, context, results) in enumerate(self.rows):
            reward = self.scorer.score_step(name, context, results, steps=self.steps)
            values = token_reward_values(token_ids, self.tokenizer, text, reward) if token_ids else [reward.total]
            rewards[index, :len(values)] = torch.tensor(values, dtype=rewards.dtype, device=rewards.device)
        return rewards


def _sql_reward_function(name):
    def reward(postprocessed_responses, processing_class, scores, labels, *, sql_reward_batch, **kwargs):
        return sql_reward_batch.reward(name)

    reward.__name__ = name
    return reward


SQL_REWARD_FUNCTIONS = {name: _sql_reward_function(name) for name in SQL_REWARD_STEPS}
