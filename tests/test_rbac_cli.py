"""Exercise output preservation without Conda, models, GPUs, or benchmark code."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]
# Exercise the actual main.py dispatch and file handling with a CPU-only policy stub.
RUN_MAIN = r"""
import json, os, runpy, sys
from types import SimpleNamespace as Namespace

def parse_json_file(params, framework_params):
    assert params == "ppo_sql" and framework_params == "sql"
    return (Namespace(output_dir="savings", response_length=256), Namespace(model_name_or_path="base"),
            Namespace(dataset_name="sharkiefff/RBAC-Text2SQL-Benchmark"), {"task": "sql", "reward_granularity": "token"}, [])

def dataset(dataset_name, model_or_tokenizer_name, cache_dir, eval_mode, tokenize_targets):
    assert eval_mode
    return Namespace(context_limit=4096)

class Policy:
    processing_class = Namespace(apply_chat_template=lambda messages, **kwargs: messages[1]["content"])
    accelerator = Namespace(num_processes=1, process_index=0, is_main_process=True)

    def __init__(self, ppo_args, adapter_path, model_args, **kwargs):
        self.length = ppo_args.response_length
        with open(os.environ["MOCK_CALLS"], "a") as log:
            log.write(json.dumps(["load", str(adapter_path), model_args.model_name_or_path, self.length]) + "\n")

    def generate_eval(self, prompts, batch_size, max_length, on_tokens):
        assert max_length + self.length == 4096
        if os.environ.get("MOCK_FAIL") == "generation":
            raise RuntimeError("generation failed")
        on_tokens([[1, 2]] * len(prompts), 2)
        return [" SELECT 1 "] * len(prompts), True

sys.modules["utils"] = Namespace(parse_json_file=parse_json_file)
sys.modules["wrappers.ppo_wrapper"] = Namespace(PPOWrapper=Policy)
sys.modules["rl_datasets.dataset_utils"] = Namespace(get_dataset=dataset)
sys.modules["accelerate.utils"] = Namespace(gather_object=lambda rows: rows, broadcast_object_list=lambda rows: rows)
sys.modules["data_process.response_cleaner"] = Namespace(
    clean_model_response=str.strip, extract_last_sql_code_block=lambda text: None, strip_code_fences=str.strip)
sys.modules["peft"] = Namespace(PeftConfig=Namespace(from_pretrained=lambda path: Namespace(base_model_name_or_path="adapter-base")))
runpy.run_path("main.py", run_name="__main__")
"""


class RbacCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="rbac preservation ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        project = self.root / "project with spaces"
        project.mkdir()
        benchmark = self.root / "benchmark with spaces"
        evaluator = benchmark / "rbac-exp/evaluation/evaluate_protocol_v2.py"
        evaluator.parent.mkdir(parents=True)
        evaluator.touch()
        for dataset in ("spider", "bird"):
            data = benchmark / f"data/selected/{dataset}/column_level_rbac_dataset_{dataset}_v3_no_sm.json"
            data.parent.mkdir(parents=True)
            data.write_text("[{}]")
        live = benchmark / "data/selected/livesqlbench-full/crud_rbac_dataset_v3_no_sm.gt.json"
        live.parent.mkdir()
        live.write_text('[{"question":"Example","gold_sql":"SELECT 1"}]')
        self.pg_version = benchmark / "data/livesqlbench-full-postgresql/pgdata/PG_VERSION"
        self.pg_version.parent.mkdir(parents=True)
        self.pg_version.write_text("17")
        self.databases = self.root / "databases"
        self.databases.mkdir()
        self.results = self.root / "results"
        self.log = self.root / "calls.jsonl"
        conda = self.root / "mock-conda"
        conda.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ["MOCK_CALLS"], "a") as log:
    log.write(json.dumps(args) + "\\n")
assert args[:5] == ["run", "--no-capture-output", "-n", "rolesql", "python"]
assert pathlib.Path(args[args.index("--role_json") + 1]).is_file()
assert pathlib.Path(args[args.index("--prediction_path") + 1]).is_file()
out = pathlib.Path(args[args.index("--output_dir") + 1])
(out / "metrics.json").write_text('{"score": 1}')
if os.environ.get("MOCK_FAIL") == "evaluation":
    sys.exit(19)
''')
        conda.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith("RBAC_") and key != "MOCK_FAIL"}
        self.env.update(
            CONDA_EXE=str(conda), RBAC_PROJECT_DIR=str(project),
            RBAC_BENCHMARK_DIR=str(benchmark), RBAC_RESULTS_DIR=str(self.results),
            RBAC_SPIDER_DB_DIR=str(self.databases), RBAC_BIRD_DB_DIR=str(self.databases),
            MOCK_CALLS=str(self.log),
        )

    def run_cli(self, mode="all", expected=0, options=(), **settings):
        if mode == "evaluate":
            command = [sys.executable, "main.py", "--mode", "evaluate_rbac", "--evaluate-only"]
        else:
            command = [sys.executable, "-c", RUN_MAIN, "--mode", "evaluate_rbac"]
            if mode == "generate":
                command.append("--generate-only")
        result = subprocess.run(
            [*command, *options], env=dict(self.env, **settings), cwd=PROJECT,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def latest(self):
        return Path((self.results / "latest_generation.txt").read_text().strip())

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    @staticmethod
    def snapshot(directory):
        return {path.relative_to(directory): path.read_bytes()
                for path in directory.rglob("*") if path.is_file()}

    def assert_preserved(self, directory, original):
        for relative, contents in original.items():
            self.assertEqual((directory / relative).read_bytes(), contents, str(relative))

    def test_checkpoint_and_evaluation_options(self):
        policy = self.root / "trained/checkpoint-42/policy"
        policy.mkdir(parents=True)
        (policy / "adapter_model.safetensors").touch()
        self.run_cli(options=["--output-dir", str(policy.parent.parent), "--checkpoint", "checkpoint-42",
                              "--dataset", "bird", "--no-execute-sql"])
        load, score = self.calls()
        self.assertEqual(load, ["load", str(policy), "adapter-base", 512])
        self.assertNotIn("--execute_sql", score)
        folder = self.latest() / "bird"
        self.assertIn("generated_tokens=2 finish=eos", (folder / "generation.log").read_text())
        self.assertEqual(json.loads((folder / "predictions.jsonl").read_text()),
                         {"source_index": 0, "prediction": "SELECT 1", "raw_response": " SELECT 1 "})

    def test_direct_checkpoint_without_output_dir(self):
        checkpoint = self.root / "run_123/checkpoints/checkpoint-42"
        policy = checkpoint / "policy"
        policy.mkdir(parents=True)
        (policy / "adapter_model.safetensors").touch()
        for path in (str(checkpoint), os.path.relpath(checkpoint, PROJECT)):
            self.run_cli("generate", options=["--checkpoint", path])
            self.assertEqual(Path(self.calls()[-1][1]).resolve(), policy)
            self.assertIn(f"adapter={policy}", (self.latest() / "run_info.txt").read_text())

    def test_sft_results_and_latest_generation_are_separate(self):
        self.env.pop("RBAC_RESULTS_DIR")
        project = Path(self.env["RBAC_PROJECT_DIR"])
        self.results = project / "rbac_results"
        self.run_cli("generate", options=["--dataset", "bird"])
        original = self.snapshot(self.results)
        checkpoint = self.root / "sft/checkpoint-42"
        policy = checkpoint / "policy"
        policy.mkdir(parents=True)
        (policy / "adapter_model.safetensors").touch()
        self.run_cli(options=["--output-dir", str(self.root), "--checkpoint", "sft/checkpoint-42",
                              "--dataset", "spider"])
        sft = project / "rbac_sft_results"
        run = Path((sft / "latest_generation.txt").read_text().strip())
        self.assertEqual(run.parent, sft)
        self.run_cli("evaluate", options=["--results-dir", str(sft)])
        self.assertEqual(len(list((run / "spider/evaluations").iterdir())), 2)
        self.assertEqual(self.snapshot(self.results), original)

    def test_repeated_runs_preserve_all_old_files_in_distinct_directories(self):
        self.run_cli()
        first = self.latest()
        original = self.snapshot(first)
        self.run_cli()
        second = self.latest()
        self.assertNotEqual(first, second)
        self.assert_preserved(first, original)
        for dataset in ("spider", "bird", "livesqlbench"):
            self.assertTrue((second / dataset / "predictions.jsonl").is_file())

    def test_evaluation_reuses_predictions_and_preserves_previous_scores(self):
        self.run_cli()
        run = self.latest()
        original = self.snapshot(run)
        self.run_cli("evaluate")
        self.assertEqual(len(self.calls()), 7)  # No second generation.
        self.assertTrue(all("load" not in args for args in self.calls()[-3:]))
        self.assert_preserved(run, original)
        self.assertEqual(self.latest(), run)
        for dataset in ("spider", "bird", "livesqlbench"):
            self.assertEqual(len(list((run / dataset / "evaluations").iterdir())), 2)

    def test_live_execution_and_default_dataset_order(self):
        prepared = self.pg_version.parents[1] / "role_data.json"
        prepared.write_text('[{"question":"Validated","gold_sql":"SELECT 2"}]')
        self.run_cli()
        load, spider, bird, live = self.calls()
        snapshot = self.latest() / "livesqlbench/role_data.json"
        self.assertEqual(json.loads(snapshot.read_text()), json.loads(prepared.read_text()))
        self.assertEqual((self.latest() / "datasets.txt").read_text().split(), ["spider", "bird", "livesqlbench"])
        for args in (spider, bird):
            self.assertIn("--db_dir", args)
            self.assertIn("--execute_sql", args)
        self.assertIn("eval.livesqlbench", live)
        self.assertIn("--execute_sql", live)
        self.assertNotIn("--db_dir", live)

    def test_live_generation_and_schema_only_scoring_need_no_postgres(self):
        self.pg_version.unlink()
        self.run_cli("generate", options=["--dataset", "livesqlbench"])
        self.assertIn("setup_livesqlbench.sh", self.run_cli("evaluate", expected=2).stderr)
        schema = self.root / "schema.json"
        schema.write_text("{}")
        self.run_cli("evaluate", options=["--schemas", str(schema)])
        load, score = self.calls()
        self.assertIn("livesqlbench", score)
        self.assertNotIn("eval.livesqlbench", score)
        self.assertNotIn("--execute_sql", score)

    def test_old_two_dataset_run_remains_scoreable_without_live(self):
        self.pg_version.unlink()
        self.run_cli("generate", RBAC_DATASETS="spider bird")
        self.run_cli("evaluate")
        self.assertEqual(len(self.calls()), 3)

    def test_explicit_older_run_and_recorded_single_dataset(self):
        self.run_cli("generate", RBAC_DATASETS="bird")
        older = self.latest()
        self.run_cli("generate")
        newer = self.latest()
        self.run_cli("evaluate", RBAC_OUTPUT_DIR=str(older))
        args = self.calls()[-1]
        self.assertEqual(args[args.index("--dataset") + 1], "bird")
        self.assertEqual(self.latest(), newer)

    def test_existing_explicit_directory_is_never_used_for_generation(self):
        existing = self.root / "legacy results"
        existing.mkdir()
        (existing / "predictions.jsonl").write_text("valuable old predictions")
        (existing / "generation.log").write_text("valuable old log")
        original = self.snapshot(existing)
        result = self.run_cli("generate", expected=1, RBAC_OUTPUT_DIR=str(existing))
        self.assertIn("FileExistsError", result.stderr)
        self.assertEqual(self.snapshot(existing), original)
        self.assertFalse((existing / "spider").exists())

    def test_failed_generation_retains_partial_files_without_changing_latest(self):
        self.run_cli("generate")
        previous = self.latest()
        failed = self.root / "failed generation"
        self.run_cli("generate", expected=1, RBAC_OUTPUT_DIR=str(failed), MOCK_FAIL="generation")
        self.assertEqual(self.latest(), previous)
        self.assertTrue((failed / "spider/predictions.jsonl").is_file())
        self.assertTrue((failed / "spider/generation.log").is_file())

    def test_failed_evaluation_can_be_retried_without_regeneration(self):
        self.run_cli(expected=19, MOCK_FAIL="evaluation")
        run = self.latest()  # All datasets finished generation before evaluation.
        original = self.snapshot(run)
        self.run_cli("evaluate")
        self.assert_preserved(run, original)
        self.assertEqual(sum("load" in args for args in self.calls()), 1)

    def test_legacy_flat_predictions_can_be_reevaluated(self):
        legacy = self.root / "old flat results"
        legacy.mkdir()
        (legacy / "predictions.jsonl").write_text('{"prediction": "SELECT 1"}\n')
        (legacy / "role_data.json").write_text("[{}]")
        (legacy / "evaluation").mkdir()
        (legacy / "evaluation/metrics.json").write_text("old scores")
        original = self.snapshot(legacy)
        self.run_cli("evaluate", RBAC_OUTPUT_DIR=str(legacy), RBAC_DATASETS="spider")
        self.assert_preserved(legacy, original)
        self.assertEqual(len(list((legacy / "evaluations").iterdir())), 1)

    def test_two_generations_competing_for_one_directory_do_not_overwrite(self):
        output = self.root / "shared output"
        env = dict(self.env, RBAC_OUTPUT_DIR=str(output), RBAC_DATASETS="spider")
        processes = [subprocess.Popen([sys.executable, "-c", RUN_MAIN, "--mode", "evaluate_rbac", "--generate-only"], env=env, cwd=PROJECT,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for _ in range(2)]
        output_logs = [process.communicate(timeout=20) for process in processes]
        self.assertEqual(sorted(process.returncode for process in processes), [0, 1], output_logs)
        self.assertEqual(len(list(output.glob("run_info.txt"))), 1)
        self.assertTrue((output / "spider/predictions.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
