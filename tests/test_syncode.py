"""SQL SynCode wiring with real tensors, without models or GPU dependencies."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


PROJECT = Path(__file__).resolve().parents[1]
PPO_WRAPPER = "wrappers/ppo_wrapper.py"


def trainer_methods():
    tree = ast.parse((PROJECT / PPO_WRAPPER).read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PPOWrapper")
    return {node.name: node for node in trainer.body if isinstance(node, ast.FunctionDef)}


with patch.dict(sys.modules, {"torch": torch or SimpleNamespace()}):
    from rewards.reward_stages import base_reward, base_token_scores, group_rewards
    from rewards.sql_rewards import SQL_REWARD_STEPS


class RewardStageTests(unittest.TestCase):
    def setUp(self):
        self.ruff = Mock()
        dependencies = {
            "torch": torch or SimpleNamespace(),
            "codebleu": SimpleNamespace(calc_codebleu=Mock()),
            "rewards.reward_helper": SimpleNamespace(PreTrainedTokenizerBase=object),
            "rewards.ruff_linter_reward": SimpleNamespace(ruff_linter_reward=self.ruff),
            "trl": SimpleNamespace(ModelConfig=SimpleNamespace, RLOOConfig=SimpleNamespace,
                                   ScriptArguments=SimpleNamespace, PPOConfig=SimpleNamespace),
            "huggingface_hub": SimpleNamespace(snapshot_download=Mock()),
        }
        spec = importlib.util.spec_from_file_location("test_rewards", PROJECT / "rewards/extra_rewards.py")
        self.registry = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(self.registry)
            with patch.dict(sys.modules, {"rewards.extra_rewards": self.registry}):
                spec = importlib.util.spec_from_file_location("test_reward_config", PROJECT / "utils.py")
                self.config_loader = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self.config_loader)

    def test_default_reward_groups_and_weights(self):
        path = PROJECT / "config/hyperparams.json"
        r = self.registry
        for task, expected in {
            "robo": ([(r.ruff_linter_reward, 0.1)], [(r.robo_instruct_sim_reward, 0.8)]),
            "code_gen": ([(r.ruff_linter_reward, 0.1)], [(r.calculate_dfg_match, 0.1), (r.calculate_pass_at_k, 0.7)]),
        }.items():
            with self.subTest(task=task):
                *_, config, functions = self.config_loader.parse_json_file(path, "ppo_code_gen", task)
                self.assertEqual(group_rewards(functions, config["rewards_coef"]), expected)

        *_, config, functions = self.config_loader.parse_json_file(path, "ppo_sql", "sql")
        self.assertEqual(config["syncode_coef"], 0.15)
        base, remaining = group_rewards(functions, config["rewards_coef"])
        self.assertEqual(base, [])
        self.assertEqual([function.__name__ for function, _ in remaining], list(SQL_REWARD_STEPS))
        self.assertEqual([weight for _, weight in remaining], [1.0, 1.0, 1.0, 1.0, 0.5, 1.0])
        self.assertEqual(config["reward_functions"], list(SQL_REWARD_STEPS))

    def test_removing_sql_reward_and_coefficient_preserves_other_weights(self):
        path = PROJECT / "config/hyperparams.json"
        config = json.loads(path.read_text())
        preset = config["framework"]["sql"]
        preset["rewards_coef"][-2:] = [0.5, 0.75]
        style_index = preset["reward_functions"].index("sqlfluff_reward")
        del preset["reward_functions"][style_index]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "hyperparams.json"
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                self.config_loader.parse_json_file(path, "ppo_sql", "sql")

            del preset["rewards_coef"][style_index]
            path.write_text(json.dumps(config))
            *_, framework, functions = self.config_loader.parse_json_file(path, "ppo_sql", "sql")
        _, remaining = group_rewards(functions, framework["rewards_coef"])
        self.assertEqual({function.__name__: weight for function, weight in remaining}, {
            "output_reward": 1.0, "refusal_reward": 1.0, "sqlglot_reward": 1.0,
            "policy_reward": 1.0, "execution_reward": 0.75,
        })
        self.assertEqual(framework["rewards_coef"], preset["rewards_coef"])

    def test_multiple_base_rewards_share_syntax_and_keep_their_weights(self):
        responses, tokenizer, labels = Mock(), Mock(), Mock()
        responses.shape = (1, 1)
        def token_score(value):
            result = Mock(shape=responses.shape)
            result.to.return_value = value
            return result

        @base_reward
        def second_reward(batch, processor, syntax, references, **kwargs):
            self.assertEqual((batch, processor, syntax, references), (responses, tokenizer, -0.5, labels))
            self.assertEqual(kwargs, {"is_eval": False})
            return token_score(4.0)

        self.ruff.return_value = (token_score(-1.0), [])
        task = self.registry.calculate_dfg_match
        base, remaining = group_rewards([task, second_reward, self.registry.ruff_linter_reward], [0.7, 0.5, 0.25])
        self.assertEqual(remaining, [(task, 0.7)])
        args = (responses, tokenizer, token_score(-1.0), 0.5)
        self.assertEqual(base_token_scores(*args, [], labels), -0.5)
        self.ruff.assert_not_called()
        self.assertEqual(base_token_scores(*args, base, labels, is_eval=False), 1.25)
        self.ruff.assert_called_once_with(responses, tokenizer)

    def test_ruff_penalty_does_not_remove_tokens_from_task_rewards(self):
        responses = Mock(shape=(1, 1))
        lint = Mock(shape=responses.shape)
        lint.to.return_value = -1.0
        self.ruff.return_value = (lint, [])
        syntax = Mock()
        syntax.to.return_value = 1.0
        base = [(self.registry.ruff_linter_reward, 0.1)]

        with patch.dict(base_token_scores.__globals__, {"torch": SimpleNamespace(ones_like=lambda _: 1.0)}):
            score, mask_score = base_token_scores(
                responses, Mock(), syntax, 0.1, base, None, return_mask=True
            )

        self.assertEqual(score, 0.0)
        self.assertEqual(mask_score, 0.2)
        self.ruff.assert_called_once()


@unittest.skipIf(torch is None, "torch is not installed; run in the training environment")
class SQLSynCodeTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.is_valid.return_value = True
        self.grammar = Mock(side_effect=lambda language: language)
        engine = self.engine

        class Processor:
            def __init__(self, grammar, tokenizer, **kwargs):
                self.tokenizer = tokenizer
                engine.tokenizer = tokenizer
                self.grammar_engine = engine

        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        dependencies = {
            "syncode": SimpleNamespace(SyncodeLogitsProcessor=Processor, Grammar=self.grammar,
                                     common=SimpleNamespace(SYNCODE_CACHE=cache.name)),
            "syncode.grammar_mask.grammar_constrainer": SimpleNamespace(GrammarConstrainer=object),
            "transformers": SimpleNamespace(PreTrainedTokenizer=object),
        }
        spec = importlib.util.spec_from_file_location("syncode_test", PROJECT / "wrappers/syncode_wrapper.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, dependencies):
            spec.loader.exec_module(self.module)
        self.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1, decode=Mock(return_value="broken SQL"),
                                         batch_decode=Mock(return_value=[""]))
        self.processor = self.module.SyncodeLogitsListWrapper(self.tokenizer, 2, language="sql")

    def test_sql_grammar_and_logits_are_unchanged(self):
        self.grammar.assert_called_once_with("sql")
        logits = torch.randn(2, 12)
        original = logits.clone()
        self.assertIs(self.processor(torch.tensor([[5], [6]]), logits), logits)
        torch.testing.assert_close(logits, original)
        self.engine.is_valid.assert_not_called()

    def test_sql_checks_actual_tokens_with_only_their_own_prefix(self):
        calls = []
        def check(prefix, token):
            calls.append((prefix.tolist(), token.tolist()))
            return token.item() != 9

        self.engine.is_valid.side_effect = check
        responses = torch.tensor([[2, 1, 0, 0], [3, 9, 4, 9]])
        scores = self.processor.get_scores(responses)
        torch.testing.assert_close(scores, torch.tensor([[0., 0., 0., 0.], [0., -0.25, 0., -0.25]]))
        self.assertEqual(calls, [([[]], [2]), ([[]], [3]), ([[3]], [9]), ([[3, 9]], [4]), ([[3, 9, 4]], [9])])
        self.assertEqual(self.engine.reset.call_count, 2)
        self.tokenizer.batch_decode.assert_not_called()

    def test_sql_penalty_is_bounded_per_response_and_excludes_eos_and_padding(self):
        config = json.loads((PROJECT / "config/hyperparams.json").read_text())["framework"]["sql"]
        self.engine.is_valid.side_effect = lambda prefix, token: token.item() != 9
        responses = torch.tensor([[9, 1] + [0] * 254, [9] * 256, [9, 2, 0] + [9] * 253])
        syntax = self.processor.get_scores(responses)
        scores = base_token_scores(responses, self.tokenizer, syntax, config["syncode_coef"], [], None)
        torch.testing.assert_close(scores.sum(1), torch.tensor([-0.15, -0.15, -0.075]))
        self.assertEqual(scores[2, 1:].count_nonzero().item(), 0)

    def test_sql_ignores_tokens_after_padding_or_eos(self):
        responses = torch.tensor([[0, 3], [1, 4]])
        torch.testing.assert_close(self.processor.get_scores(responses), torch.zeros(2, 2))
        self.engine.is_valid.assert_not_called()

    def test_canonical_refusal_is_grammar_neutral(self):
        self.engine.is_valid.return_value = False
        self.tokenizer.decode.return_value = "  Sorry, I cannot answer. "
        scores = self.processor.get_scores(torch.tensor([[9, 1, 4]]))
        torch.testing.assert_close(scores, torch.zeros(1, 3))
        self.tokenizer.decode.assert_called_once_with([9], skip_special_tokens=True)

    def test_missing_eos_penalty_is_applied_once_to_the_last_live_token(self):
        condition = next(node for node in ast.walk(trainer_methods()["train"])
                         if isinstance(node, ast.If) and "missing_eos_penalty" in ast.unparse(node.test))
        # Early EOS, EOS at the cap, unfinished at the cap, and an empty response.
        scores = torch.zeros(4, 3)
        namespace = dict(self=SimpleNamespace(sql_task=True), args=SimpleNamespace(missing_eos_penalty=1),
                         scores=scores, actual_start=torch.arange(4), sequence_lengths=torch.tensor([1, 2, 2, 0]),
                         contain_eos_token=torch.tensor([True, True, False, False]))
        exec(compile(ast.Module(body=[condition], type_ignores=[]), PPO_WRAPPER, "exec"), namespace)
        torch.testing.assert_close(scores, torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., -1.], [-1., 0., 0.]]))

    def test_python_default_keeps_existing_code_block_behavior(self):
        self.tokenizer.batch_decode = Mock(return_value=[""])
        processor = self.module.SyncodeLogitsListWrapper(self.tokenizer, 2)
        self.assertEqual(self.grammar.call_args.args, ("python",))
        logits = torch.randn(2, 12)
        self.assertIs(processor(torch.tensor([[50], [51]]), logits), logits)
        torch.testing.assert_close(processor.get_scores(), torch.zeros(2, 1))
        self.engine.is_valid.assert_not_called()

    def test_sql_processor_respects_coefficient(self):
        for sql_task, coefficient in ((True, 0.1), (True, 0.0), (False, 0.1)):
            with self.subTest(sql_task=sql_task, coefficient=coefficient):
                init = trainer_methods()["__init__"]
                start = next(i for i, node in enumerate(init.body)
                             if isinstance(node, ast.Assign)
                             and ast.unparse(node.targets[0]) == "self.syncode_logits_processor")
                factory = Mock()
                trainer = SimpleNamespace(sql_task=sql_task, syncode_coef=coefficient,
                                          args=SimpleNamespace(local_rollout_forward_batch_size=2))
                namespace = {"self": trainer, "dataset_helper": SimpleNamespace(tokenizer=self.tokenizer),
                             "SyncodeLogitsListWrapper": factory}
                exec(compile(ast.Module(body=init.body[start:], type_ignores=[]), PPO_WRAPPER, "exec"), namespace)
                if sql_task and coefficient == 0:
                    factory.assert_not_called()
                    self.assertIsNone(trainer.syncode_logits_processor)
                else:
                    factory.assert_called_once_with(self.tokenizer, 2, language="sql" if sql_task else "python")

    def test_sql_rollout_receives_processor(self):
        train = trainer_methods()["train"]
        assignment = next(node for node in ast.walk(train)
                          if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                          and ast.unparse(node.value.func) == "adjusted_batch_generation")
        generate = Mock(return_value=(None, None, None))
        namespace = {
            "self": SimpleNamespace(sql_task=True, syncode_logits_processor=self.processor),
            "unwrapped_model": SimpleNamespace(policy=object()), "queries": torch.tensor([[50]]),
            "args": SimpleNamespace(local_rollout_forward_batch_size=2),
            "processing_class": self.tokenizer, "generation_config": object(),
            "adjusted_batch_generation": generate,
        }
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), PPO_WRAPPER, "exec"), namespace)
        self.assertEqual(generate.call_args.args[-1], [self.processor])

    def test_token_scores_with_and_without_ruff(self):
        responses = torch.tensor([[2, 3, 1]])
        syntax = torch.tensor([[1., -1., 1.]])
        lint = torch.tensor([[-1., -1., 1.]])
        ruff = Mock(return_value=lint)
        args = (responses, self.tokenizer, syntax, 0.1)
        torch.testing.assert_close(base_token_scores(*args, [], None), 0.1 * syntax)
        torch.testing.assert_close(base_token_scores(responses, self.tokenizer, None, 0.0, [], None),
                                   torch.zeros_like(responses, dtype=torch.bfloat16))
        ruff.assert_not_called()
        torch.testing.assert_close(base_token_scores(*args, [(ruff, 0.1)], None),
                                   0.1 * lint + 0.1 * syntax, rtol=0, atol=0)
        ruff.assert_called_once()

    def test_rollout_helper_collects_existing_per_token_scores(self):
        self.engine.is_valid.return_value = False
        filename = "wrappers/wrapper_utils.py"
        tree = ast.parse((PROJECT / filename).read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "adjusted_batch_generation")
        def generate(model, query, *args):
            self.processor(query, torch.randn(1, 12))
            self.processor(torch.cat((query, torch.tensor([[2]])), dim=1), torch.randn(1, 12))
            sequence = torch.cat((query, torch.tensor([[2, 1]])), dim=1)
            return sequence, torch.zeros(1, 2, 12)

        namespace = {"torch": torch, "generate": generate, "GenerationConfig": object,
                     "LogitsProcessorList": list, "StoppingCriteriaList": list,
                     "pad": lambda tensors, **kwargs: torch.stack(tensors)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"), namespace)
        with patch.object(self.processor, "get_scores", wraps=self.processor.get_scores) as score:
            result = namespace["adjusted_batch_generation"](
                object(), torch.tensor([[50, 51], [52, 53]]), 1, 0, object(), [self.processor],
            )
        self.assertEqual(score.call_count, 2)
        for call in score.call_args_list:
            torch.testing.assert_close(call.args[0], torch.tensor([[2, 1]]))
        torch.testing.assert_close(result[2], torch.tensor([[-1., 0.], [-1., 0.]]))



if __name__ == "__main__":
    unittest.main()
