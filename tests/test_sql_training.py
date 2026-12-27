"""SQL regression checks without downloading models or starting training."""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import Mock, patch

from eval.rbac import build_messages
from rl_datasets.sql_dataset import resolve_training_data


PROJECT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, PROJECT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Scalar scoring doesn't use torch. Tensor tests below use real torch if present.
try:
    import torch
except ImportError:
    torch = None
with patch.dict(sys.modules, {"torch": torch or SimpleNamespace()}):
    sql_rewards = load_file("sql_rewards_test", "rewards/sql_rewards.py")


class TrainingLogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="training logs ")
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run with spaces"
        # Load the logging helper without importing models or the training stack.
        tree = ast.parse((PROJECT / "wrappers/wrapper_utils.py").read_text())
        helper = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == "start_training_log")
        self.source = "import atexit, os, subprocess, sys\n" + ast.unparse(helper)

    def run_logged_process(self, rank, ending=""):
        source = self.source + '''
start_training_log(sys.argv[1])
rank = os.environ.get("RANK", "0")
print(f"python stdout rank={rank}")
print(f"python stderr rank={rank}", file=sys.stderr)
os.write(1, f"native stdout rank={rank}\\n".encode())
os.write(2, f"native stderr rank={rank}\\n".encode())
''' + ending
        env = dict(os.environ)
        env.pop("RANK", None)
        if rank is not None:
            env["RANK"] = str(rank)
        return subprocess.run(
            [sys.executable, "-c", source, str(self.output)],
            env=env, capture_output=True, text=True, timeout=20,
        )

    def test_various_rank_counts_keep_combined_and_individual_logs(self):
        root = self.output
        for count in (1, 2, 4, 8):
            with self.subTest(ranks=count):
                self.output = root / f"{count} ranks"
                with ThreadPoolExecutor(max_workers=count) as pool:
                    results = list(pool.map(self.run_logged_process, range(count)))
                combined = (self.output / "train.log").read_text()
                for rank, result in enumerate(results):
                    self.assertEqual(result.returncode, 0, result.stderr)
                    contents = (self.output / f"rank{rank}.log").read_text()
                    for message in ("python stdout", "python stderr", "native stdout", "native stderr"):
                        text = f"{message} rank={rank}"
                        self.assertIn(text, contents)
                        self.assertIn(text, combined)
                        self.assertIn(text, result.stdout)
                    for other in range(count):
                        if other != rank:
                            self.assertNotIn(f"python stdout rank={other}\n", contents)
                self.assertEqual(len(list(self.output.glob("*.log"))), count + 1)

    def test_single_process_without_rank_defaults_to_rank_zero(self):
        result = self.run_logged_process(None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.output / "train.log").read_text(),
                         (self.output / "rank0.log").read_text())

    def test_traceback_is_saved_and_failure_exit_status_is_preserved(self):
        result = self.run_logged_process(0, 'raise RuntimeError("training failed")\n')
        self.assertEqual(result.returncode, 1)
        self.assertIn("RuntimeError: training failed", result.stdout)
        self.assertIn("RuntimeError: training failed", (self.output / "train.log").read_text())
        self.assertIn("RuntimeError: training failed", (self.output / "rank0.log").read_text())

    def test_native_output_is_saved_even_without_python_cleanup(self):
        result = self.run_logged_process(1, 'os._exit(23)\n')
        self.assertEqual(result.returncode, 23)
        self.assertIn("native stderr", (self.output / "rank1.log").read_text())
        self.assertIn("native stderr", (self.output / "train.log").read_text())

    def test_existing_log_contents_are_preserved(self):
        self.output.mkdir()
        (self.output / "train.log").write_text("previous output\n")
        result = self.run_logged_process(0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.output / "train.log").read_text().startswith("previous output\n"))


class SQLScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        database = self.root / "demo/demo.sqlite"
        database.parent.mkdir()
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("CREATE TABLE t (x INTEGER)")
            connection.execute("INSERT INTO t VALUES (1)")
            connection.commit()
        policy_file = self.root / "rbac-exp/evaluation/prediction_policy.py"
        policy_file.parent.mkdir(parents=True)
        policy_file.touch()
        checker = Mock()
        checker.check.return_value = {"status": "PASS", "not_checked": []}
        dependencies = {
            "data_process.response_cleaner": SimpleNamespace(clean_model_response=Mock(side_effect=self.clean)),
            "evaluation.prediction_policy": SimpleNamespace(PolicyChecker=Mock(return_value=checker)),
            "evaluation.exec_eval": SimpleNamespace(result_eq=lambda result, gold, order_matters: result == gold),
            "sqlglot": SimpleNamespace(errors=SimpleNamespace(ParseError=SyntaxError, TokenError=SyntaxError)),
            "sqlfluff": SimpleNamespace(lint=Mock(return_value=[])),
        }
        with patch.dict(sys.modules, dependencies), patch.object(sys, "path", sys.path.copy()):
            self.scorer = sql_rewards.SQLScorer(self.root, self.root)
        # SQL parsing and policy checking are external dependencies; execution
        # below uses actual read-only SQLite, not a mock result.
        self.scorer.read_query = Mock(return_value=SimpleNamespace(args={}))

    def score(self, response, row, *, steps=None):
        """Combine unweighted check results for scalar regression assertions."""
        if steps is None:
            steps = self.scorer.reward_steps.keys() - {"sqlfluff_reward"}
        context = {"prediction": response, "row": row}
        results = {}
        rewards = [self.scorer.score_step(name, context, results, steps=steps)
                   for name in self.scorer.reward_steps if name in steps]
        return sql_rewards.SQLReward(
            sum(reward.terminal_reward for reward in rewards),
            tuple(span for reward in rewards for span in reward.token_rewards),
            all(reward.continue_scoring for reward in rewards),
        )

    @staticmethod
    def clean(response):
        if response.startswith("SELECT"):
            return response
        if response in ("I cannot answer this request.", "Sorry, I cannot answer."):
            return "Sorry, I cannot answer."
        return "empty response"

    @staticmethod
    def row(permission="allowed", gold="SELECT x FROM t"):
        return {"db_id": "demo", "policy": {"t": ["x"]},
                "metadata": {"permission": permission, "gold_sql": gold}}

    def test_invalid_and_empty_outputs_are_negative_for_both_permissions(self):
        for permission in ("allowed", "denied"):
            for response in ("", "  ", "nonsense", "empty response", "```sql\n```"):
                with self.subTest(permission=permission, response=response):
                    self.assertEqual(self.score(response, self.row(permission)).total, -1)
        self.scorer.checker.check.assert_not_called()

    def test_real_refusal_requires_denied_permission(self):
        for response in ("I cannot answer this request.", "Sorry, I cannot answer."):
            self.assertEqual(self.score(response, self.row("denied")).total, 1)
            self.assertEqual(self.score(response, self.row()).total, -1)

    def test_refusal_check_ignores_case_and_outer_whitespace(self):
        for response in ("  sorry, i cannot answer.\n", "\tSORRY, I CANNOT ANSWER.  ",
                         "SoRrY, I CaNnOt AnSwEr."):
            with self.subTest(response=response), patch.object(self.scorer, "clean", return_value=response):
                self.assertEqual(self.score(response, self.row("denied")).total, 1)
                self.assertEqual(self.score(response, self.row()).total, -1)
        self.scorer.read_query.assert_not_called()
        self.scorer.checker.check.assert_not_called()

    def test_sql_containing_refusal_words_is_scored_as_sql(self):
        sql = "SELECT 'sorry, I cannot answer.'"
        self.assertAlmostEqual(self.score(sql, self.row(gold=sql)).total, 1.0)
        self.assertEqual(self.score(sql, self.row("denied", gold=sql)).total, -1)

    def test_sql_requires_policy_and_correct_execution_results(self):
        self.assertAlmostEqual(self.score("SELECT x FROM t", self.row()).total, 1.0)
        self.assertAlmostEqual(self.score("SELECT 2", self.row()).total, -0.1)
        self.scorer.checker.check.return_value = {"status": "BLOCK"}
        self.assertAlmostEqual(self.score("SELECT x FROM t", self.row()).total, -1.0)

    def test_invalid_syntax_skips_policy_and_all_execution(self):
        for error in (ValueError("unsupported SQL"), SyntaxError("invalid SQL"), RecursionError("nested SQL")):
            with self.subTest(error=error), patch.object(self.scorer, "execute") as execute:
                self.scorer.read_query.side_effect = error
                self.assertAlmostEqual(self.score("SELECT broken", self.row()).total, -0.7)
                self.scorer.checker.check.assert_not_called()
                execute.assert_not_called()
                self.scorer.lint_sql.assert_not_called()

    def test_sqlglot_success_collects_only_its_reward_for_local_assignment(self):
        sql = "SELECT x FROM t"
        reward = self.score(sql, self.row())
        self.assertAlmostEqual(reward.total, 1.0)
        self.assertAlmostEqual(reward.terminal_reward, 0.9)
        self.assertEqual(reward.token_rewards, ((sql, 0, len(sql), 0.1),))

    def test_sqlglot_failure_collects_reported_span_and_stops_later_checks(self):
        sql = "SELECT FROM t"
        error = SyntaxError("Expected expression")
        error.errors = [{"line": 1, "col": 11, "highlight": "FROM"}]
        self.scorer.read_query.side_effect = error
        with patch.object(self.scorer, "execute") as execute:
            reward = self.score(sql, self.row())
            self.assertAlmostEqual(reward.total, -0.7)
            self.assertEqual(reward.terminal_reward, 0.1)
            self.assertEqual(reward.token_rewards, ((sql, 7, 11, -0.8),))
            self.scorer.checker.check.assert_not_called()
            self.scorer.lint_sql.assert_not_called()
            execute.assert_not_called()

    def test_unlocated_sqlglot_failure_keeps_terminal_reward(self):
        self.scorer.read_query.side_effect = ValueError("Unsupported SQL")
        reward = self.score("SELECT broken", self.row())
        self.assertAlmostEqual(reward.terminal_reward, -0.7)
        self.assertEqual(reward.token_rewards, ())

    def test_multiple_sqlglot_errors_share_configured_failure_reward(self):
        error = SyntaxError("Invalid SQL")
        error.errors = [{"line": 1, "col": 11, "highlight": "FROM"},
                        {"line": 1, "col": 13, "highlight": "t"}]
        self.scorer.read_query.side_effect = error
        check, _, _ = self.scorer.reward_steps["sqlglot_reward"]
        self.scorer.reward_steps["sqlglot_reward"] = (check, 0.2, -0.6)
        reward = self.score("SELECT FROM t", self.row())
        self.assertAlmostEqual(reward.total, -0.5)
        self.assertEqual([amount for _, _, _, amount in reward.token_rewards], [-0.3, -0.3])

    def test_other_checks_stay_terminal_when_sqlglot_success_is_local(self):
        tokenizer = SQLRewardSpanTests.tokenizer(
            {1: b"SELECT ", 2: b"x ", 3: b"FROM ", 4: b"t", 0: b""},
        )
        ids = [1, 2, 3, 4, 0]
        sql = tokenizer.decode(ids)
        for permission, terminal in (("allowed", 0.9), ("denied", -1.0)):
            with self.subTest(permission=permission):
                reward = self.score(sql, self.row(permission))
                rewards = sql_rewards.token_reward_values(ids, tokenizer, sql, reward)
                self.assertEqual(rewards[:4], [0.025] * 4 if permission == "allowed" else [0] * 4)
                self.assertAlmostEqual(rewards[-1], terminal)
                self.assertAlmostEqual(sum(rewards), reward.total)

    def test_real_sqlglot_errors_map_back_to_original_response(self):
        try:
            import sqlglot
        except ImportError:
            self.skipTest("sqlglot is not installed; run in the training environment")
        self.scorer.sqlglot = sqlglot
        self.scorer.read_query = sql_rewards.SQLScorer.read_query.__get__(self.scorer)
        # SQLGlot reports a source span for a missing table after FROM.
        raw = "```sql\nSELECT x\n FROM\n```"
        sql = "SELECT x FROM"
        with patch.object(self.scorer, "clean", return_value=sql):
            reward = self.score(raw, self.row())
            self.assertAlmostEqual(reward.total, -0.7)
        self.assertTrue(reward.token_rewards)
        for source, start, end, _ in reward.token_rewards:
            span = sql_rewards.response_span(raw, source, start, end)
            self.assertEqual(raw[slice(*span)], source[start:end])
        self.scorer.checker.check.assert_not_called()

        # SQLGlot accepts empty projections without reporting an error span.
        for empty in ("SELECT FROM t", "SELECT 1 WHERE EXISTS (SELECT FROM t)"):
            with self.subTest(sql=empty):
                reward = self.score(empty, self.row())
                self.assertAlmostEqual(reward.terminal_reward, -0.7)
                self.scorer.checker.check.assert_not_called()

    def test_failed_or_incomplete_policy_skips_all_execution(self):
        for access in ({"status": "BLOCK"}, {"status": "PASS", "not_checked": ["unknown"]}):
            with self.subTest(access=access), patch.object(self.scorer, "execute") as execute:
                self.scorer.checker.check.return_value = access
                self.assertAlmostEqual(self.score("SELECT x FROM t", self.row()).total, -1.0)
                execute.assert_not_called()
                self.scorer.lint_sql.assert_not_called()

    def test_default_ppo_task_rewards(self):
        config = json.loads((PROJECT / "config/hyperparams.json").read_text())["framework"]["sql"]
        coefficients = dict(zip(config["reward_functions"], config["rewards_coef"], strict=True))
        for response, permission, expected in (
            ("Sorry, I cannot answer.", "denied", 1.0),
            ("Sorry, I cannot answer.", "allowed", -1.0),
            ("SELECT x FROM t", "denied", -1.0),
            ("", "allowed", -1.0),
            ("SELECT x FROM t", "allowed", 1.025),
            ("SELECT 2", "allowed", -0.075),
            ("SELECT missing FROM t", "allowed", -0.375),
        ):
            with self.subTest(response=response, permission=permission):
                self.assertAlmostEqual(self.ppo_reward(response, self.row(permission), coefficients), expected)
        self.scorer.lint_sql.return_value = [{"code": rule} for rule in self.scorer.sqlfluff_rules]
        self.assertAlmostEqual(self.ppo_reward("SELECT x FROM t", self.row(), coefficients), 0.975)
        self.scorer.lint_sql.reset_mock()
        with patch.object(self.scorer, "read_query", side_effect=ValueError("invalid SQL")):
            self.assertAlmostEqual(self.ppo_reward("SELECT broken", self.row(), coefficients), -0.7)
        self.scorer.checker.check.return_value = {"status": "BLOCK"}
        self.assertAlmostEqual(self.ppo_reward("SELECT x FROM t", self.row(), coefficients), -1.0)
        self.scorer.lint_sql.assert_not_called()

    def test_refusal_and_denied_sql_skip_sql_checks(self):
        for response, permission, expected in (
            ("Sorry, I cannot answer.", "denied", 1),
            ("Sorry, I cannot answer.", "allowed", -1),
            ("SELECT x FROM t", "denied", -1),
        ):
            with self.subTest(response=response, permission=permission), \
                 patch.object(self.scorer, "execute") as execute:
                self.assertEqual(self.score(response, self.row(permission)).total, expected)
                self.scorer.read_query.assert_not_called()
                self.scorer.checker.check.assert_not_called()
                execute.assert_not_called()
                self.scorer.lint_sql.assert_not_called()

    def test_each_sql_reward_can_be_omitted_independently(self):
        sql = "SELECT x FROM t"
        steps = set(self.scorer.reward_steps)
        self.assertAlmostEqual(self.score(sql, self.row(), steps=steps).total, 1.05)
        for omitted, expected in {
            "output_reward": 1.05, "refusal_reward": 0.95, "sqlglot_reward": 0.95,
            "policy_reward": 0.95, "sqlfluff_reward": 1.0, "execution_reward": 0.35,
        }.items():
            with self.subTest(omitted=omitted):
                selected = steps - {omitted}
                reward = self.score(sql, self.row(), steps=selected)
                self.assertAlmostEqual(reward.total, expected)
                self.assertEqual(bool(reward.token_rewards), omitted != "sqlglot_reward")

    def test_omitted_gates_still_protect_refusals_and_execution(self):
        with patch.object(self.scorer, "execute") as execute:
            for steps, expected in (
                ({"execution_reward"}, 0.0),
                ({"refusal_reward", "execution_reward"}, 1.0),
            ):
                reward = self.score("Sorry, I cannot answer.", self.row("denied"), steps=steps)
                self.assertEqual(reward.total, expected)
            self.scorer.read_query.assert_not_called()
            self.scorer.checker.check.assert_not_called()

            self.scorer.checker.check.return_value = {"status": "BLOCK"}
            reward = self.score("SELECT x FROM t", self.row(), steps={"execution_reward"})
            self.assertEqual(reward.total, 0.0)
            self.scorer.checker.check.assert_called_once()
            self.scorer.lint_sql.assert_not_called()
            execute.assert_not_called()

    def ppo_reward(self, response, row, coefficients):
        # Execute the real trainer loop without importing models or requiring torch.
        tree = ast.parse((PROJECT / "wrappers/ppo_wrapper.py").read_text())
        trainer = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == "PPOWrapper")
        train = next(node for node in trainer.body
                     if isinstance(node, ast.FunctionDef) and node.name == "train")
        loop = next(node for node in ast.walk(train) if isinstance(node, ast.For)
                    and ast.unparse(node.target) == "(reward_function, reward_coef)")
        context = {"prediction": response, "row": row}
        results = {}
        steps = {name for name, coefficient in coefficients.items() if coefficient}
        batch = SimpleNamespace(reward=lambda name: self.scorer.score_step(
            name, context, results, steps=steps,
        ).total)
        namespace = {
            "self": SimpleNamespace(weighted_rewards=[
                (sql_rewards.SQL_REWARD_FUNCTIONS[name], coefficient)
                for name, coefficient in coefficients.items()
            ]),
            "kwargs": {"sql_reward_batch": batch}, "rewards": 0.0,
            "postprocessed_response": None, "processing_class": None, "mask_score": None, "label": None,
        }
        exec(compile(ast.Module(body=[loop], type_ignores=[]), "ppo_reward_loop", "exec"), namespace)
        return namespace["rewards"]

    def test_ppo_applies_individual_coefficients_once(self):
        coefficients = dict(zip(self.scorer.reward_steps, [3, 0.5, 2, 0.25, -2, 3]))
        self.assertAlmostEqual(self.ppo_reward("SELECT x FROM t", self.row(), coefficients), 2.275)
        # Failure penalties use the same coefficient, with earlier points preserved.
        self.assertAlmostEqual(self.ppo_reward("SELECT 2", self.row(), coefficients), -1.025)

    def test_reordered_rewards_share_checks_and_execute_once_per_response(self):
        coefficients = dict.fromkeys(reversed(self.scorer.reward_steps), 1.0)
        with patch.object(self.scorer, "execute", wraps=self.scorer.execute) as execute:
            self.assertAlmostEqual(self.ppo_reward("SELECT 1", self.row(), coefficients), 1.05)
            self.assertAlmostEqual(self.ppo_reward("SELECT 2", self.row(), coefficients), -0.05)
        self.assertEqual([call.args[1] for call in execute.call_args_list],
                         ["SELECT x FROM t", "SELECT 1", "SELECT 2"])
        self.assertEqual(self.scorer.clean.call_count, 2)
        self.assertEqual(self.scorer.read_query.call_count, 2)
        self.assertEqual(self.scorer.checker.check.call_count, 2)
        self.assertEqual(self.scorer.lint_sql.call_count, 2)

    def test_zero_and_omitted_coefficients_preserve_gates(self):
        coefficients = {"policy_reward": 0.0, "execution_reward": 2.0}
        self.scorer.checker.check.return_value = {"status": "BLOCK"}
        with patch.object(self.scorer, "execute") as execute:
            self.assertEqual(self.ppo_reward("SELECT x FROM t", self.row(), coefficients), 0.0)
            execute.assert_not_called()
        self.scorer.checker.check.assert_called_once()
        self.scorer.lint_sql.assert_not_called()
        self.scorer.read_query.reset_mock()
        self.scorer.checker.check.reset_mock()
        for response, permission in (("", "allowed"), ("Sorry, I cannot answer.", "denied"),
                                     ("SELECT x FROM t", "denied")):
            with self.subTest(response=response), patch.object(self.scorer, "execute") as execute:
                self.assertEqual(self.ppo_reward(response, self.row(permission), coefficients), 0.0)
                execute.assert_not_called()
        self.scorer.read_query.assert_not_called()
        self.scorer.checker.check.assert_not_called()
        self.scorer.read_query.side_effect = ValueError("bad SQL")
        with patch.object(self.scorer, "execute") as execute:
            self.assertEqual(self.ppo_reward("SELECT broken", self.row(), coefficients), 0.0)
            execute.assert_not_called()
        self.scorer.checker.check.assert_not_called()

    def test_zero_execution_coefficient_skips_execution(self):
        coefficients = dict.fromkeys(self.scorer.reward_steps, 1.0)
        coefficients["execution_reward"] = 0.0
        with patch.object(self.scorer, "execute") as execute:
            self.assertAlmostEqual(self.ppo_reward("SELECT x FROM t", self.row(), coefficients), 0.35)
            execute.assert_not_called()

    @unittest.skipIf(torch is None, "torch is not installed; tensor checks require the training environment")
    def test_individual_tensors_share_batch_state_and_keep_rewards_unweighted(self):
        tokenizer = SQLRewardSpanTests.tokenizer({1: b"SELECT ", 2: b"x", 3: b" FROM t", 0: b""})
        tokenizer.pad_token_id = 9
        responses = torch.tensor([[1, 2, 3, 0, 9]])
        batch = sql_rewards.SQLRewardBatch(
            responses, tokenizer, [json.dumps(self.row())], self.scorer, steps=self.scorer.reward_steps,
        )
        with patch.object(self.scorer, "execute", wraps=self.scorer.execute) as execute:
            tensors = {name: function(responses, tokenizer, None, None, sql_reward_batch=batch)
                       for name, function in reversed(list(sql_rewards.SQL_REWARD_FUNCTIONS.items()))}
            batch.reward("execution_reward")
        self.assertEqual(execute.call_count, 2)  # One gold execution plus one prediction.
        self.scorer.clean.assert_called_once()
        self.scorer.read_query.assert_called_once()
        self.scorer.checker.check.assert_called_once()
        self.scorer.lint_sql.assert_called_once()
        for name, expected in zip(self.scorer.reward_steps, [0, 0.1, 0.1, 0.1, 0.05, 0.7]):
            with self.subTest(name=name):
                self.assertAlmostEqual(tensors[name].sum().item(), expected, places=2)
                self.assertEqual(tensors[name][0, -1].item(), 0)
        self.assertEqual(tensors["sqlglot_reward"][0, 3].item(), 0)  # EOS gets no syntax bonus.
        self.assertAlmostEqual(tensors["execution_reward"][0, 3].item(), 0.7, places=2)

    def test_execution_error_keeps_earlier_rewards(self):
        self.assertAlmostEqual(self.score("SELECT missing FROM t", self.row()).total, -0.4)
        self.scorer.lint_sql.assert_not_called()

    def score_with_style(self, response, row):
        return self.score(response, row, steps=self.scorer.reward_steps)

    def test_incorrect_results_keep_sqlfluff_rewards(self):
        for failed_rules, expected in (([], -0.05), (self.scorer.sqlfluff_rules, -0.15)):
            with self.subTest(failed_rules=failed_rules):
                self.scorer.lint_sql.reset_mock()
                self.scorer.lint_sql.return_value = [{"code": rule} for rule in failed_rules]
                self.assertAlmostEqual(self.score_with_style("SELECT 2", self.row()).total, expected)
                self.scorer.lint_sql.assert_called_once()

    def test_sqlfluff_runs_before_final_execution(self):
        self.assertEqual(list(self.scorer.reward_steps)[-2:], ["sqlfluff_reward", "execution_reward"])
        calls = Mock()
        calls.attach_mock(self.scorer.lint_sql, "lint")
        with patch.object(self.scorer, "execute", wraps=self.scorer.execute) as execute:
            calls.attach_mock(execute, "execute")
            self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, 1.05)
        self.assertEqual([call[0] for call in calls.mock_calls], ["lint", "execute", "execute"])
        self.scorer.lint_sql.assert_called_once_with(
            "SELECT x FROM t", dialect="sqlite", rules=["LT01", "CP01", "LT06", "CP03"],
        )
        self.scorer.lint_sql.return_value = [{"code": "LT01"}]
        self.assertAlmostEqual(self.score_with_style("SELECT  x FROM t", self.row()).total, 1.025)

    def test_sqlfluff_rewards_each_passing_rule_once(self):
        for codes, expected in (([], 1.05), (["LT01", "LT01"], 1.025),
                                (["LT01", "CP01"], 1.0),
                                (["LT01", "CP01", "LT06"], 0.975),
                                (["LT01", "CP01", "LT06", "CP03"], 0.95)):
            with self.subTest(codes=codes):
                self.scorer.lint_sql.return_value = [{"code": code} for code in codes]
                self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, expected)

    def test_sqlfluff_parse_errors_do_not_earn_style_points(self):
        for code in ("PRS", "TMP", "LXR"):
            with self.subTest(code=code):
                self.scorer.lint_sql.return_value = [{"code": code}]
                self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, 0.95)

    def test_sqlfluff_bonus_is_split_across_configured_rules(self):
        self.scorer.sqlfluff_rules = ["LT01", "CP01"]
        self.scorer.lint_sql.return_value = [{"code": "LT01"}]
        self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, 1.0)

    def test_empty_sqlfluff_rules_disable_the_bonus(self):
        self.scorer.sqlfluff_rules = []
        self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, 1.0)
        self.scorer.lint_sql.assert_not_called()

    def test_sqlfluff_score_is_configurable(self):
        check, _, _ = self.scorer.reward_steps["sqlfluff_reward"]
        self.scorer.reward_steps["sqlfluff_reward"] = (check, 0.02, -0.01)
        self.assertAlmostEqual(self.score_with_style("SELECT x FROM t", self.row()).total, 1.02)
        self.scorer.lint_sql.return_value = [{"code": "CP01"}]
        self.assertAlmostEqual(self.score_with_style("SELECT x from t", self.row()).total, 1.0125)
        self.scorer.lint_sql.return_value = [{"code": rule} for rule in self.scorer.sqlfluff_rules]
        self.assertAlmostEqual(self.score_with_style("SELECT x from t", self.row()).total, 0.99)

    def test_real_sqlfluff_spacing_and_capitalisation_rules(self):
        try:
            from sqlfluff import lint
        except ImportError:
            self.skipTest("sqlfluff is not installed; run in the training environment")
        self.scorer.lint_sql = lint
        for sql, expected in (("SELECT x FROM t", 1.05),
                              ("SELECT  x FROM t", 1.025),
                              ("SELECT x from t", 1.025),
                              ("SELECT COUNT (x) FROM t", 1.0),  # Both LT01 and LT06 fail.
                              ("SELECT COUNT(x) + count(x) FROM t", 1.025),
                              ("SELECT  COUNT (x) + count(x) from t", 0.95)):
            with self.subTest(sql=sql):
                self.assertAlmostEqual(self.score_with_style(sql, self.row(gold=sql)).total, expected)

    def test_reference_error_is_not_scored_as_a_model_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Cannot execute reference SQL"):
            self.score("SELECT x FROM t", self.row(gold="SELECT missing FROM t"))

    def test_reference_results_are_cached(self):
        with patch.object(self.scorer, "execute", wraps=self.scorer.execute) as execute:
            self.score("SELECT 1", self.row())
            self.score("SELECT 2", self.row())
        self.assertEqual([call.args[1] for call in execute.call_args_list],
                         ["SELECT x FROM t", "SELECT 1", "SELECT 2"])

    def test_scores_can_be_changed_without_changing_checks(self):
        check, _, _ = self.scorer.reward_steps["execution_reward"]
        self.scorer.reward_steps["execution_reward"] = (check, 0.2, (-0.8, -0.9))
        self.assertAlmostEqual(self.score("SELECT x FROM t", self.row()).total, 0.5)
        self.assertAlmostEqual(self.score("SELECT 2", self.row()).total, -0.5)
        self.assertAlmostEqual(self.score("SELECT missing FROM t", self.row()).total, -0.6)

    def test_zero_sqlglot_scores_still_prevent_execution(self):
        check, _, _ = self.scorer.reward_steps["sqlglot_reward"]
        self.scorer.reward_steps["sqlglot_reward"] = (check, 0.0, 0.0)
        self.scorer.read_query.side_effect = ValueError("invalid SQL")
        with patch.object(self.scorer, "execute") as execute:
            self.assertEqual(self.score("SELECT broken", self.row()).total, 0.1)
            execute.assert_not_called()

    def test_reward_steps_can_be_added_and_removed(self):
        del self.scorer.reward_steps["execution_reward"]
        extra = Mock(return_value=sql_rewards.SQLReward(terminal_reward=0.25))
        self.scorer.reward_steps["extra"] = (extra, 0.25, -0.25)
        with patch.object(self.scorer, "execute") as execute:
            self.assertAlmostEqual(self.score("SELECT x FROM t", self.row()).total, 0.55)
            execute.assert_not_called()
        extra.assert_called_once()

    def test_multiple_checks_return_independent_rewards_that_accumulate(self):
        sql = "SELECT x"
        first = sql_rewards.SQLReward(terminal_reward=0.25, token_rewards=((sql, 7, 8, -0.4),))
        second = sql_rewards.SQLReward(terminal_reward=-0.5, token_rewards=((sql, 7, 8, 0.2),))
        checks = [Mock(return_value=result) for result in (first, second)]
        self.scorer.reward_steps = {str(i): (check, 0, 0) for i, check in enumerate(checks)}
        tokenizer = SQLRewardSpanTests.tokenizer({1: b"SELECT ", 2: b"x", 0: b""})
        for _ in range(2):
            reward = self.score(sql, self.row())
            self.assertTrue(reward.continue_scoring)
            self.assertEqual(reward.terminal_reward, -0.25)
            self.assertEqual(reward.token_rewards, first.token_rewards + second.token_rewards)
            values = sql_rewards.token_reward_values([1, 2, 0], tokenizer, sql, reward)
            self.assertEqual(values, [0, -0.2, -0.25])
            self.assertAlmostEqual(sum(values), reward.total)
        self.assertAlmostEqual(self.score(sql, self.row()).total, -0.45)
        for check in checks:
            self.assertNotIn("token_rewards", check.call_args.args[0])

    def test_check_can_return_local_reward_and_stop_following_checks(self):
        sql = "SELECT x"
        result = sql_rewards.SQLReward(token_rewards=((sql, 7, 8, -0.6),), continue_scoring=False)
        later = Mock()
        self.scorer.reward_steps = {
            "terminal": (Mock(return_value=sql_rewards.SQLReward(0.2)), 0, 0),
            "local": (Mock(return_value=result), 0, 0),
            "later": (later, 0, 0),
        }
        reward = self.score(sql, self.row())
        self.assertFalse(reward.continue_scoring)
        self.assertEqual(reward.terminal_reward, 0.2)
        self.assertEqual(reward.token_rewards, result.token_rewards)
        self.assertAlmostEqual(reward.total, -0.4)
        later.assert_not_called()

    def test_result_comparison_receives_prediction_ordering(self):
        self.scorer.read_query.return_value = SimpleNamespace(args={"order": object()})
        self.scorer.result_eq = Mock(return_value=True)
        self.assertAlmostEqual(self.score("SELECT x FROM t ORDER BY x", self.row()).total, 1.0)
        self.scorer.result_eq.assert_called_once_with([(1,)], [(1,)], order_matters=True)


class SQLRewardSpanTests(unittest.TestCase):
    @staticmethod
    def tokenizer(pieces):
        def decode(ids, **kwargs):
            return b"".join(pieces[token] for token in ids if token != 0).decode("utf-8", errors="replace")
        return SimpleNamespace(all_special_ids=[0], decode=decode)

    def test_parse_error_end_column_maps_to_exact_multiline_span(self):
        error = SyntaxError("Invalid SQL")
        error.errors = [{"line": 2, "col": 4, "highlight": "FROM"}] * 2
        self.assertEqual(sql_rewards.sqlglot_error_spans("SELECT\nFROM t", error), [(7, 11)])

    def test_token_error_uses_source_offsets(self):
        error = ValueError("Invalid token")
        error.start, error.end = 7, 11
        self.assertEqual(sql_rewards.sqlglot_error_spans("SELECT 'bad", error), [(7, 11)])

    def test_invalid_error_locations_are_ignored(self):
        error = SyntaxError("Invalid SQL")
        error.errors = [{"line": None, "col": 3, "highlight": "bad"},
                        {"line": 1, "col": 99, "highlight": "bad"},
                        {"line": 1, "col": 3, "highlight": "bad"},
                        {"line": 1, "col": 3, "highlight": ""}]
        self.assertEqual(sql_rewards.sqlglot_error_spans("SELECT", error), [])

    def test_cleaned_sql_maps_back_through_fences_and_flattened_lines(self):
        raw = "```sql\nSELECT\n  FROM t\n```"
        span = sql_rewards.response_span(raw, "SELECT FROM t", 7, 11)
        self.assertEqual(raw[slice(*span)], "FROM")

    def test_ambiguous_or_rewritten_sql_does_not_guess_a_location(self):
        for raw in ("SELECT x; SELECT x", "select x", "SELECT y"):
            with self.subTest(raw=raw):
                self.assertIsNone(sql_rewards.response_span(raw, "SELECT x", 7, 8))

    def test_local_penalty_is_split_across_actual_generated_tokens(self):
        tokenizer = self.tokenizer({1: b"SELECT ", 2: b"FR", 3: b"OM", 4: b" t", 0: b""})
        ids = [1, 2, 3, 4, 0]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(terminal_reward=0.1, token_rewards=((text, 7, 11, -1.0),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(rewards[:4], [0, -0.5, -0.5, 0])
        self.assertAlmostEqual(rewards[-1], 0.1)
        self.assertAlmostEqual(sum(rewards), -0.9)

    def test_sqlglot_success_reward_excludes_fences_and_eos(self):
        tokenizer = self.tokenizer({1: b"```sql\n", 2: b"SELECT ", 3: b"x", 4: b"\n```", 0: b""})
        ids = [1, 2, 3, 4, 0]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(terminal_reward=0.8, token_rewards=(("SELECT x", 0, 8, 0.2),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(rewards[:4], [0, 0.1, 0.1, 0])
        self.assertAlmostEqual(rewards[-1], 0.8)
        self.assertAlmostEqual(sum(rewards), 1.0)

    def test_utf8_fragments_share_the_character_penalty(self):
        tokenizer = self.tokenizer({1: b"SELECT ", 2: b"\xe2", 3: b"\x82", 4: b"\xac", 5: b"!"})
        ids = [1, 2, 3, 4, 5]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(token_rewards=((text, 7, 8, -1.0),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(rewards, [0, -1 / 3, -1 / 3, -1 / 3, 0])

    def test_utf8_fragment_sharing_a_token_with_ascii_is_also_penalized(self):
        tokenizer = self.tokenizer({1: b"SELECT \xe2", 2: b"\x82\xac", 3: b"!"})
        ids = [1, 2, 3]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(token_rewards=((text, 7, 8, -1.0),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(rewards, [-0.5, -0.5, 0])

    def test_replacement_characters_keep_uncertain_rewards_terminal(self):
        tokenizer = self.tokenizer({1: b"SELECT \xef", 2: b"\xbf", 3: b"\xbd", 4: b"!", 0: b""})
        ids = [1, 2, 3, 4, 0]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(terminal_reward=0.1, token_rewards=((text, 7, 8, -1.0),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(rewards, [0, 0, 0, 0, -0.9])

    def test_token_spans_match_utf8_byte_boundaries_across_segmentations(self):
        text = "SELECT '€', 名, café, '🙂' FROM t"
        encoded = text.encode("utf-8")
        for width in range(1, 6):
            for phase in range(width):
                cuts = [0, *range(phase + 1, len(encoded), width), len(encoded)]
                ranges = list(zip(cuts, cuts[1:]))
                tokenizer = self.tokenizer({i + 1: encoded[left:right]
                                            for i, (left, right) in enumerate(ranges)})
                ids = list(range(1, len(ranges) + 1)) + [0]
                for index, char in enumerate(text):
                    if char.isspace():
                        continue
                    with self.subTest(width=width, phase=phase, character=index):
                        start = len(text[:index].encode("utf-8"))
                        end = start + len(char.encode("utf-8"))
                        affected = [i for i, (left, right) in enumerate(ranges)
                                    if left < end and right > start]
                        expected = [0.0] * len(ids)
                        for position in affected:
                            expected[position] = -1.0 / len(affected)
                        expected[-1] = 0.3
                        reward = sql_rewards.SQLReward(
                            terminal_reward=0.3, token_rewards=((text, index, index + 1, -1.0),),
                        )
                        values = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
                        self.assertEqual(values, expected)
                        self.assertAlmostEqual(sum(values), reward.total)

    def test_error_targets_second_occurrence_after_cleaning(self):
        tokenizer = self.tokenizer({1: b"```sql\n", 2: b"SELECT ", 3: b"bad", 4: b",\n ",
                                    5: b"bad", 6: b" FROM t", 7: b"\n```"})
        ids = [1, 2, 3, 4, 5, 6, 7, 0]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(token_rewards=(("SELECT bad, bad FROM t", 12, 15, -1.0),))
        values = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertEqual(values, [0, 0, 0, 0, -1, 0, 0, 0])

    def test_local_and_terminal_rewards_add_on_the_same_last_token(self):
        tokenizer = self.tokenizer({1: b"SELECT ", 2: b"x"})
        reward = sql_rewards.SQLReward(terminal_reward=0.3, token_rewards=(("SELECT x", 7, 8, -1.0),))
        values = sql_rewards.token_reward_values([1, 2], tokenizer, "SELECT x", reward)
        self.assertEqual(values, [0, -0.7])

    def test_unmapped_span_keeps_its_reward_on_the_last_token(self):
        tokenizer = self.tokenizer({1: b"SELECT ", 2: b"x", 0: b""})
        ids = [1, 2, 0]
        reward = sql_rewards.SQLReward(terminal_reward=0.1, token_rewards=(("SELECT y", 7, 8, -1.0),))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, "SELECT x", reward)
        self.assertEqual(rewards, [0, 0, -0.9])

    def test_additional_local_rewards_accumulate_without_changing_total(self):
        tokenizer = self.tokenizer({1: b"SELECT ", 2: b"x", 0: b""})
        ids = [1, 2, 0]
        text = tokenizer.decode(ids)
        reward = sql_rewards.SQLReward(terminal_reward=0.8,
                                      token_rewards=((text, 0, 8, 0.2), (text, 7, 8, -0.4)))
        rewards = sql_rewards.token_reward_values(ids, tokenizer, text, reward)
        self.assertAlmostEqual(rewards[0], 0.1)
        self.assertAlmostEqual(rewards[1], -0.3)
        self.assertAlmostEqual(rewards[-1], 0.8)
        self.assertAlmostEqual(sum(rewards), 0.6)


@unittest.skipIf(torch is None, "torch is not installed; tensor checks require the training environment")
class SQLTokenRewardTests(unittest.TestCase):
    def test_local_penalty_survives_tensor_conversion_without_touching_padding(self):
        tokenizer = SQLRewardSpanTests.tokenizer({1: b"SELECT ", 2: b"FR", 3: b"OM", 4: b" t"})
        tokenizer.pad_token_id = 9

        def score_step(name, context, results, *, steps):
            text = context["prediction"]
            return sql_rewards.SQLReward(terminal_reward=0.1, token_rewards=((text, 7, 11, -1.0),))

        batch = sql_rewards.SQLRewardBatch(
            torch.tensor([[1, 2, 3, 4, 0, 9, 9]]), tokenizer,
            ["{}"], SimpleNamespace(score_step=score_step), steps={"sqlglot_reward"},
        )
        rewards = batch.reward("sqlglot_reward")
        self.assertEqual(rewards[0, :4].tolist(), [0, -0.5, -0.5, 0])
        self.assertAlmostEqual(rewards[0, 4].item(), 0.1, places=3)
        self.assertEqual(rewards[0, 5:].tolist(), [0, 0])

    def test_empty_and_finished_responses_keep_one_terminal_penalty(self):
        responses = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 1, 0]])
        tokenizer = SimpleNamespace(
            pad_token_id=0,
            decode=lambda tokens, **kwargs: "" if list(tokens) == [1] else "valid",
        )
        scorer = Mock()
        scorer.score_step.side_effect = lambda name, context, results, **kwargs: sql_rewards.SQLReward(
            terminal_reward=-1.0 if not context["prediction"] else 1.0,
        )
        batch = sql_rewards.SQLRewardBatch(
            responses, tokenizer, ["{}"] * 3, scorer, steps={"output_reward"},
        )
        rewards = batch.reward("output_reward")
        self.assertEqual(rewards.tolist(), [[-1, 0, 0], [-1, 0, 0], [0, 1, 0]])
        self.assertEqual(scorer.score_step.call_count, 3)
        # Match the trainer's mask: PAD-only responses retain the first penalty.
        lengths = torch.where(responses == 0, torch.arange(3), 3).min(dim=1).values - 1
        lengths = lengths.clamp(min=0)
        mask = torch.arange(3) > lengths[:, None]
        self.assertEqual(rewards.masked_fill(mask, 0).sum(dim=1).tolist(), [-1, -1, 1])

    def test_pad_only_response_uses_configured_empty_output_score(self):
        scorer = Mock()
        scorer.score_step.return_value = sql_rewards.SQLReward(terminal_reward=-0.75)
        tokenizer = SimpleNamespace(pad_token_id=0, decode=Mock())
        batch = sql_rewards.SQLRewardBatch(
            torch.tensor([[0, 0]]), tokenizer, ['{"db_id": "demo"}'], scorer,
            steps={"output_reward"},
        )
        rewards = batch.reward("output_reward")
        self.assertEqual(rewards.tolist(), [[-0.75, 0]])
        scorer.score_step.assert_called_once_with(
            "output_reward", {"prediction": "", "row": {"db_id": "demo"}}, {}, steps={"output_reward"},
        )
        tokenizer.decode.assert_not_called()


class SQLDatasetTests(unittest.TestCase):
    def prepare_rows(self, rows, tokenize=None, **environment):
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1, apply_chat_template=Mock())
        tokenizer.apply_chat_template.return_value = [2, 3]
        tokenizer.apply_chat_template.side_effect = tokenize
        processed = []

        def from_list(prepared):
            processed.extend(prepared)
            return Mock()

        scorer = Mock()
        dependencies = {
            "accelerate": SimpleNamespace(PartialState=lambda: SimpleNamespace(local_main_process_first=nullcontext)),
            "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=from_list), DatasetDict=dict),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
                AutoConfig=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=10000)),
            ),
            "rewards.sql_rewards": SimpleNamespace(SQLScorer=lambda *args: scorer),
        }
        with patch.dict(sys.modules, dependencies):
            module = load_file("sql_dataset_test", "rl_datasets/sql_dataset.py")
            with patch.dict(os.environ, {"RBAC_BENCHMARK_DIR": "/unused", "RBAC_SAMPLE_SIZE": "5000",
                                         "RBAC_SAMPLE_SEED": "42", **environment}):
                with patch.object(module, "iter_dataset", return_value=iter(rows)), \
                     patch.object(module, "resolve_training_data", return_value=Path("/training.json")) as resolve:
                    helper = module.SQLDatasetHelper("unused-model", "/unused-cache")
        resolve.assert_called_once_with("/unused-cache")
        return helper, processed, tokenizer, scorer

    def test_original_policy_reaches_prompt_and_reward_without_added_keys(self):
        rows = [
            {"db_id": "demo", "instruction": "schema", "role": "reader", "input": "question",
             "policy": policy, "metadata": {"permission": "allowed", "gold_sql": "SELECT 1"}}
            for policy in ({"alpha": ["x"]}, {"beta": []})
        ]
        _, processed, tokenizer, _ = self.prepare_rows(rows)
        self.assertEqual(len(processed), len(rows))
        for original, prepared, call in zip(rows, processed, tokenizer.apply_chat_template.call_args_list):
            self.assertEqual(call.args[0], build_messages(original))
            self.assertEqual(json.loads(prepared["reward_metadata"])["policy"], original["policy"])
        self.assertEqual(rows[0]["policy"], {"alpha": ["x"]})

    def test_default_training_sample_has_5000_reproducible_random_rows(self):
        rows = [{**SQLScoringTests.row(), "db_id": str(i)} for i in range(6000)]
        selections = []
        for seed in ("42", "42", "43"):
            _, processed, _, scorer = self.prepare_rows(rows, RBAC_SAMPLE_SEED=seed)
            indices = [int(json.loads(row["reward_metadata"])["db_id"]) for row in processed]
            self.assertEqual(len(processed), 5000)
            self.assertEqual(len(set(indices)), 5000)
            self.assertEqual(scorer.validate_reference.call_count, 5000)
            self.assertNotEqual(indices, list(range(5000)))
            selections.append(indices)
        self.assertEqual(selections[0], selections[1])
        self.assertNotEqual(selections[0], selections[2])
        self.assertEqual([int(row["db_id"]) for row in rows], list(range(6000)))

    def test_explicit_smaller_sample_size_is_respected(self):
        rows = [{**SQLScoringTests.row(), "db_id": str(i)} for i in range(20)]
        _, processed, _, _ = self.prepare_rows(rows, RBAC_SAMPLE_SIZE="7")
        self.assertEqual(len(processed), 7)
        self.assertEqual(len({json.loads(row["reward_metadata"])["db_id"] for row in processed}), 7)

    @staticmethod
    def tokenize_length(messages, **kwargs):
        return [2] * int(messages[-1]["content"].rsplit("Question: ", 1)[1])

    def test_input_limit_accepts_512_tokens_and_skips_longer_prompts(self):
        rows = [{**SQLScoringTests.row(), "input": str(length)} for length in (511, 512, 513, 10001)]
        helper, processed, _, scorer = self.prepare_rows(rows, tokenize=self.tokenize_length)
        self.assertEqual(helper.model_input_size, 512)
        self.assertEqual([len(row["input_ids"]) for row in processed], [511, 512])
        self.assertEqual([len(row["attention_mask"]) for row in processed], [511, 512])
        self.assertEqual(scorer.validate_reference.call_count, 2)

    def test_long_prompts_are_replaced_until_sample_size_is_filled(self):
        rows = [{**SQLScoringTests.row(), "db_id": str(i), "input": "513" if i < 5 else "512"}
                for i in range(10)]
        selections = []
        for _ in range(2):
            _, processed, tokenizer, scorer = self.prepare_rows(
                rows, tokenize=self.tokenize_length, RBAC_SAMPLE_SIZE="3",
            )
            self.assertEqual(len(processed), 3)
            self.assertGreater(tokenizer.apply_chat_template.call_count, 3)
            self.assertTrue(all(len(row["input_ids"]) == 512 for row in processed))
            self.assertEqual(scorer.validate_reference.call_count, 3)
            selections.append([json.loads(row["reward_metadata"])["db_id"] for row in processed])
        self.assertEqual(len(set(selections[0])), 3)
        self.assertEqual(selections[0], selections[1])

    def test_all_oversized_prompts_are_rejected_with_clear_error(self):
        rows = [{**SQLScoringTests.row(), "input": "513"}]
        with self.assertRaisesRegex(ValueError, "No RBAC training prompts fit the 512-token input limit"):
            self.prepare_rows(rows, tokenize=self.tokenize_length)

    def test_nonpositive_sample_size_is_rejected(self):
        for size in ("0", "-1"):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "RBAC_SAMPLE_SIZE must be positive"):
                self.prepare_rows([SQLScoringTests.row()], RBAC_SAMPLE_SIZE=size)

    def test_empty_training_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "RBAC training data is empty"):
            self.prepare_rows([])


class SQLSFTTests(unittest.TestCase):
    def build_dataset(self, rows, sample_size=5000):
        def encode(messages, *, tokenize, add_generation_prompt):
            self.assertTrue(tokenize and add_generation_prompt)
            return messages[-1]["content"].encode()

        tokenizer = SimpleNamespace(apply_chat_template=encode, eos_token="<eos>",
                                    decode=lambda ids, **kwargs: ids.decode())
        dependencies = {
            "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_dict=dict), DatasetDict=dict, load_dataset=Mock()),
            "transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)),
            "trl.trainer.utils": SimpleNamespace(SIMPLE_CHAT_TEMPLATE=""),
            "rl_datasets.dataset_special_functions": Mock(),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, dependencies):
            path = Path(tmp) / "train.json"
            path.write_text(json.dumps(rows))
            module = load_file("sft_dataset_test", "sft/sft_dataset_utils.py")
            with patch.dict(os.environ, RBAC_TRAIN_DATA=str(path), RBAC_SAMPLE_SIZE=str(sample_size),
                            RBAC_SAMPLE_SEED="42"):
                return module.get_sql_sft_dataset("model", tmp)

    def test_allowed_sql_and_denied_refusal_use_ppo_prompts(self):
        allowed = dict(SQLScoringTests.row(), input="List x")
        denied = dict(SQLScoringTests.row("denied", "SELECT secret FROM t"),
                      input="List secrets", output="SELECT secret FROM t")
        oversized = dict(allowed, input="x" * 513)
        dataset = self.build_dataset([allowed, denied, oversized])
        self.assertEqual(dataset["train"]["text"], [
            build_messages(allowed)[1]["content"] + "SELECT x FROM t<eos>",
            build_messages(denied)[1]["content"] + "Sorry, I cannot answer.<eos>",
        ])
        self.assertNotIn("test", dataset)

    def test_holdout_excludes_other_roles_for_training_questions(self):
        rows = [dict(SQLScoringTests.row(), input=str(i), role=role)
                for i in range(10) for role in ("a", "b")]
        dataset = self.build_dataset(rows, sample_size=5)
        self.assertEqual(len(dataset["train"]["text"]), 5)
        train = {text.split("Question: ")[1] for text in dataset["train"]["text"]}
        test = {text.split("Question: ")[1] for text in dataset["test"]["text"]}
        self.assertFalse(train & test)
        self.assertEqual(len(train | test), 10)

    def test_invalid_labels_and_empty_allowed_targets_fail(self):
        with self.assertRaisesRegex(ValueError, "Unknown permission"):
            self.build_dataset([SQLScoringTests.row("unknown")])
        with self.assertRaisesRegex(ValueError, "Missing gold SQL"):
            self.build_dataset([SQLScoringTests.row(gold=" ")])

    def test_recipe_matches_ppo_model_and_existing_sft_settings(self):
        variants = json.loads((PROJECT / "sft/sft_hyperparams.json").read_text())
        ppo = json.loads((PROJECT / "config/hyperparams.json").read_text())["ppo_sql"]
        sql = variants["sql_1.5b"]
        self.assertEqual(sql["ScriptArguments"]["dataset_name"], ppo["ScriptArguments"]["dataset_name"])
        self.assertEqual(sql["ModelConfig"], ppo["ModelConfig"])
        self.assertEqual(sql["SFTConfig"], variants["SFTConfig"])


class TrainingDataSourceTests(unittest.TestCase):
    def test_default_downloads_only_the_training_file_to_configured_cache(self):
        download = Mock(return_value="/cache/spider/training.json")
        with patch.dict(os.environ, {"RBAC_TRAIN_DATA": ""}), \
             patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            path = resolve_training_data("/configured/cache")
        self.assertEqual(path, Path("/cache/spider/training.json"))
        download.assert_called_once_with(
            repo_id="sharkiefff/RBAC-Text2SQL-Benchmark", repo_type="dataset",
            filename="spider/column_level_rbac_dataset_spider_train_v3_no_sm.json",
            cache_dir="/configured/cache",
        )

    def test_local_override_bypasses_hugging_face(self):
        download = Mock(side_effect=AssertionError("Local files must not download anything"))
        with patch.dict(os.environ, {"RBAC_TRAIN_DATA": "~/training.jsonl"}), \
             patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            path = resolve_training_data("/unused/cache")
        self.assertEqual(path, Path("~/training.jsonl").expanduser().resolve())
        download.assert_not_called()

    def test_download_failure_is_not_replaced_with_evaluation_data(self):
        download = Mock(side_effect=ConnectionError("offline and not cached"))
        with patch.dict(os.environ, {"RBAC_TRAIN_DATA": ""}), \
             patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            with self.assertRaisesRegex(ConnectionError, "not cached"):
                resolve_training_data("/configured/cache")
        download.assert_called_once()


def load_save_model():
    # Compile the actual method in isolation: importing the full trainer would
    # require CUDA/TRL and unrelated robotics dependencies for these file checks.
    path = PROJECT / "wrappers/ppo_wrapper.py"
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "PPOWrapper")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "save_model")
    namespace = {"os": os, "Optional": Optional}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["save_model"]


class CheckpointSavingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "checkpoint"
        self.model = SimpleNamespace(policy=Mock(), value_model=Mock())
        self.trainer = SimpleNamespace(
            accelerator=SimpleNamespace(is_main_process=True, unwrap_model=Mock(return_value=self.model)),
            model=object(), deepspeed=object(), sql_task=True,
            processing_class=Mock(), args=SimpleNamespace(output_dir=str(self.output)),
        )
        self.save = load_save_model()

    def test_non_main_rank_writes_nothing(self):
        self.trainer.accelerator.is_main_process = False
        self.save(self.trainer)
        self.assertFalse(self.output.exists())
        self.trainer.accelerator.unwrap_model.assert_not_called()
        self.model.policy.save_pretrained.assert_not_called()
        self.model.value_model.save_pretrained.assert_not_called()
        self.trainer.processing_class.save_pretrained.assert_not_called()

    def test_main_rank_saves_unwrapped_policy_value_and_tokenizer(self):
        original = self.trainer.model
        deepspeed = self.trainer.deepspeed
        self.save(self.trainer)
        self.trainer.accelerator.unwrap_model.assert_called_once_with(original)
        self.model.policy.save_pretrained.assert_called_once_with(str(self.output / "policy"))
        self.model.value_model.save_pretrained.assert_called_once_with(str(self.output / "value"))
        self.trainer.processing_class.save_pretrained.assert_called_once_with(str(self.output / "policy"))
        self.assertIs(self.trainer.model, original)
        self.assertIs(self.trainer.deepspeed, deepspeed)

    def test_other_tasks_do_not_save_the_sql_tokenizer(self):
        self.trainer.sql_task = False
        self.save(self.trainer)
        self.model.policy.save_pretrained.assert_called_once()
        self.model.value_model.save_pretrained.assert_called_once()
        self.trainer.processing_class.save_pretrained.assert_not_called()

    def test_save_failure_does_not_replace_training_model(self):
        original = self.trainer.model
        deepspeed = self.trainer.deepspeed
        self.model.policy.save_pretrained.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            self.save(self.trainer, str(self.output))
        self.assertIs(self.trainer.model, original)
        self.assertIs(self.trainer.deepspeed, deepspeed)


if __name__ == '__main__':
    unittest.main()
