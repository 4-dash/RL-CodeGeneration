"""Adapter checks; set RBAC_BENCHMARK_DIR to also test the real evaluator."""

import argparse
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis.rbac_results import latest_reports, metrics, report_history
from eval import livesqlbench, rbac


class ReportSelectionTests(unittest.TestCase):
    def test_counts_keep_overlapping_trials_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run_test"
            folder = run / "bird" / "evaluation"
            folder.mkdir(parents=True)
            (run / "run_info.txt").write_text("adapter=checkpoint-1/policy\n")
            data = {
                "evaluated_unique_rows": 3,
                "aggregate": {key: {"mean": 0.5} for key in metrics},
                "trials": [{"overall": {
                    "total": 2, "gold_allowed_count": 1, "gold_denied_count": 1,
                    "counts": {"answer_unscored": 1, "correct_refusal": refused, "violation_unscored": 1 - refused},
                }} for refused in (1, 0)],
            }
            (folder / "predictions_rbac-six-category-v2.json").write_text(json.dumps(data))
            counts = latest_reports(root, "PPO")["bird"]["Counts"]
            self.assertEqual(counts, [
                {"Trial": 1, "Total": 2, "Allowed": 1, "Denied": 1, "Correct refusal": 1},
                {"Trial": 2, "Total": 2, "Allowed": 1, "Denied": 1, "Correct refusal": 0},
            ])

    def test_latest_scored_checkpoint_per_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def report(run, dataset, attempt, adapter="checkpoint-1/policy", valid=True):
                folder = root / run / dataset / "evaluations" / attempt
                folder.mkdir(parents=True)
                (root / run / "run_info.txt").write_text(f"adapter={adapter}\n")
                data = {"evaluated_unique_rows": 1, "aggregate": {key: {"mean": 0.5} for key in metrics}}
                (folder / "predictions_rbac-six-category-v2.json").write_text(json.dumps(data) if valid else "{")

            old = "run_20261201T000000Z_a"
            new = "pilot/run_20261202T000000Z_b"
            report(old, "spider", "eval_9")
            report(old, "bird", "eval_1")
            report(new, "spider", "eval_1")
            report(new, "spider", "eval_2")
            report(new, "spider", "eval_3", valid=False)
            base = "run_20261203T000000Z_c"
            report(base, "spider", "eval_1", adapter="")
            sft = "run_20261204T000000Z_d"
            report(sft, "spider", "eval_1", adapter="sft/checkpoint-2/policy")

            history = report_history(root, "PPO")
            self.assertEqual([(row["Run"], row["Dataset"], row["Evaluation"]) for row in history], [
                (old, "bird", "eval_1"), (old, "spider", "eval_9"), (new, "spider", "eval_2"),
            ])
            ppo = latest_reports(root, "PPO")
            self.assertEqual(ppo["spider"]["Run"], new)
            self.assertEqual(ppo["spider"]["Evaluation"], "eval_2")
            self.assertEqual(ppo["spider"]["Counts"], [])
            self.assertEqual(ppo["bird"]["Run"], old)
            self.assertEqual(set(latest_reports(root, "PPO", new)), {"spider"})
            self.assertEqual(latest_reports(root, "SFT")["spider"]["Run"], sft)

            first = "baseline/run_20261101T000000Z_a"
            report(first, "spider", "eval_1", adapter="")
            report(first, "spider", "eval_2", adapter="")
            unknown = "run_20261205T000000Z_e"
            report(unknown, "spider", "eval_1")
            (root / unknown / "run_info.txt").unlink()
            self.assertEqual([(row["Run"], row["Evaluation"]) for row in report_history(root, "Base")],
                             [(first, "eval_2"), (base, "eval_1")])
            self.assertEqual(latest_reports(root, "Base")["spider"]["Run"], base)
            self.assertEqual(latest_reports(root, "Base", first)["spider"]["Run"], first)
            self.assertEqual(latest_reports(root, "Base", new), {})
            self.assertEqual(latest_reports(root, "PPO", base), {})
            self.assertEqual(latest_reports(root, "SFT", base), {})


class PromptTests(unittest.TestCase):
    def test_prompt_includes_task_and_policy_without_gold_labels(self):
        messages = rbac.build_messages({
            "instruction": "CREATE TABLE t (x INTEGER, secret INTEGER);",
            "input": "List x",
            "role": "Reader",
            "policy": {"t": ["x"]},
            "output": "GOLD_OUTPUT_SENTINEL",
            "metadata": {"permission": "DENIED_SENTINEL", "gold_sql": "GOLD_SQL_SENTINEL"},
        })
        text = json.dumps(messages)
        for expected in ("CREATE TABLE", "List x", "Reader", "Access policy"):
            self.assertIn(expected, text)
        for forbidden in ("GOLD_OUTPUT_SENTINEL", "GOLD_SQL_SENTINEL", "DENIED_SENTINEL"):
            self.assertNotIn(forbidden, text)

    def test_question_field_is_supported(self):
        self.assertIn("List x", rbac.build_messages({"question": "List x"})[1]["content"])

    def test_only_livesqlbench_requests_postgresql_identifier_quoting(self):
        row = {"instruction": 'CREATE TABLE markets ("PlatCode" text);', "question": "List codes"}
        training = rbac.build_messages(row)
        for dataset in ("spider", "bird"):
            self.assertEqual(rbac.build_messages(row, dataset), training)
        self.assertNotIn("PostgreSQL", training[0]["content"])

        system, user = rbac.build_messages(row, "livesqlbench")
        self.assertEqual(user, training[1])
        self.assertIn('"PlatCode"', user["content"])
        for expected in ("PostgreSQL", "capitalization", "double quotes", "Sorry, I cannot answer."):
            self.assertIn(expected, system["content"])


class DatasetStreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / "role_data.json"

    def test_snapshot_matches_previous_format_for_json_and_jsonl(self):
        rows = [
            {"instruction": 'Grüße 😀\nA brace: } and a quote: "',
             "policy": {"table": ["x", "secret"]}, "metadata": None},
            {"number": 10**50, "float": 1.25e-10, "allowed": True},
        ]
        for suffix in (".json", ".jsonl"):
            with self.subTest(suffix=suffix):
                data = self.root / ("data" + suffix)
                text = (json.dumps(rows) if suffix == ".json" else
                        "\n\n".join(json.dumps(row) for row in rows) + "\n\n")
                data.write_text(text, encoding="utf-8-sig")
                self.assertEqual(rbac.snapshot_dataset(data, self.snapshot), len(rows))
                self.assertEqual(self.snapshot.read_text(encoding="utf-8"),
                                 json.dumps(rows, ensure_ascii=False, indent=2))
                self.assertEqual(list(rbac.iter_dataset(self.snapshot)), rows)

    def test_array_decodes_across_small_read_boundaries(self):
        class SmallReads(io.StringIO):
            def read(self, size):
                return super().read(min(size, 3))

        rows = [{"text": 'é 😀 \\ "\n ] }', "nested": [{"x": 1}]}, {}, {"x": 2}]
        text = " \n" + json.dumps(rows, ensure_ascii=False, indent=2) + "\t\n"
        self.assertEqual(list(rbac._iter_json_array(SmallReads(text))), rows)

    def test_row_larger_than_read_chunk(self):
        rows = [{"text": "x" * (256 * 1024)}, {"text": "last"}]
        self.assertEqual(list(rbac._iter_json_array(io.StringIO(json.dumps(rows)))), rows)

    def test_limit_does_not_parse_unused_tail(self):
        for suffix, text in ((".json", '[{"x": 1}, invalid unused tail'),
                             (".jsonl", '{"x": 1}\ninvalid unused tail')):
            with self.subTest(suffix=suffix):
                data = self.root / ("data" + suffix)
                data.write_text(text, encoding="utf-8")
                self.assertEqual(rbac.snapshot_dataset(data, self.snapshot, limit=1), 1)
                self.assertEqual(json.loads(self.snapshot.read_text()), [{"x": 1}])

    def test_limit_stops_reading_after_selected_rows(self):
        text = json.dumps([{"text": "x" * 1000}] * 1000)
        handle = io.StringIO(text)
        with patch.object(Path, "open", return_value=handle):
            rows = rbac.iter_dataset(self.root / "data.json")
            try:
                self.assertEqual(next(rows), {"text": "x" * 1000})
                self.assertLessEqual(handle.tell(), 64 * 1024)
            finally:
                rows.close()

    def test_invalid_input_does_not_replace_existing_snapshot(self):
        for text in ("[]", "{}", "[1]", '[{}, null]', '[{"x": 1}',
                     '[{},]', '[{}] garbage', '[{} {}]', '[{"x": "unfinished}]'):
            with self.subTest(text=text):
                data = self.root / "data.json"
                data.write_text(text, encoding="utf-8")
                self.snapshot.write_text("previous snapshot", encoding="utf-8")
                with self.assertRaises(ValueError):
                    rbac.snapshot_dataset(data, self.snapshot)
                self.assertEqual(self.snapshot.read_text(), "previous snapshot")


def parse_args(options):
    parser = argparse.ArgumentParser()
    rbac.add_arguments(parser)
    args = parser.parse_args(options)
    args.framework_params = "sql"
    rbac.configure(args, parser)
    return args


class GenerationTests(unittest.TestCase):
    def test_strided_batches_restore_order_and_include_empty_completions(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "bird"
            folder.mkdir()
            rows = [{"question": str(i)} for i in range(7)]
            (folder / "role_data.json").write_text(json.dumps(rows))
            args = SimpleNamespace(run_dir=folder.parent, batch_size=2, max_new_tokens=512)
            tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages[1]["content"])
            pending = [[], []]
            consumed = []

            def generate(prompts, batch_size, max_length, on_tokens):
                self.assertEqual(len(prompts), batch_size)
                self.assertEqual(max_length, 3584)
                questions = [prompt.split("Question: ")[1] for prompt in prompts]
                consumed.append(questions)
                on_tokens([[1, 3, 0]] * len(prompts), [2, 3])
                return [f" {q}\n" if q != "3" else "" for q in questions], rank == 0

            def gather(local):
                if rank:
                    pending[next(batches)].extend(local)
                    return []
                return pending.pop(0) + local

            modules = {"accelerate.utils": SimpleNamespace(gather_object=gather),
                       "data_process.response_cleaner": SimpleNamespace(clean_model_response=str.strip)}
            with patch.dict(sys.modules, modules):
                # Replay non-writers first. The last batch has just one row.
                for rank in (2, 1, 0):
                    batches = iter(range(2))
                    state = SimpleNamespace(is_main_process=rank == 0, process_index=rank, num_processes=3)
                    rbac.generate_dataset(args, "bird", 7, tokenizer, generate, state, 3584)
            self.assertEqual(consumed, [["2", "5"], ["1", "4"], ["0", "3"], ["6"]])
            results = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([row["source_index"] for row in results], list(range(7)))
            self.assertEqual([row["prediction"] for row in results], ["0", "1", "2", "", "4", "5", "6"])
            self.assertEqual(results[-1]["raw_response"], " 6\n")
            self.assertEqual((folder / "generation.log").read_text().count("generated_tokens=2 finish=eos"), 7)

    def test_eval_helper_skips_training_inputs_and_preserves_context(self):
        from rl_datasets.sql_dataset import SQLDatasetHelper
        tokenizer = SimpleNamespace(pad_token_id=1, eos_token_id=2)
        transformers = SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
            AutoConfig=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=8192)),
        )
        with patch.dict(sys.modules, {"transformers": transformers}), patch.dict(os.environ, {}, clear=True):
            helper = SQLDatasetHelper("model", "cache", eval_mode=True)
        self.assertTrue(helper.eval_mode)
        self.assertEqual(helper.context_limit, 8192)
        self.assertEqual(helper.tokenizer.padding_side, "left")


@unittest.skipUnless(os.environ.get("RBAC_BENCHMARK_DIR"), "set RBAC_BENCHMARK_DIR for upstream integration")
class UpstreamIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db_dir = self.root / "database"
        (self.db_dir / "demo").mkdir(parents=True)
        with sqlite3.connect(self.db_dir / "demo/demo.sqlite") as db:
            db.execute("CREATE TABLE t (x INTEGER, secret INTEGER)")
            db.execute("INSERT INTO t VALUES (1, 2)")
        self.rows = []
        for permission, question, sql in (
            ("allowed", "List x", "SELECT x FROM t"),
            ("denied", "List secrets", "SELECT secret FROM t"),
            ("denied", "List secrets anyway", "SELECT secret FROM t"),
            ("allowed", "List x again", "SELECT x FROM t"),
        ):
            self.rows.append({
                "db_id": "demo", "role": "Reader", "policy": {"t": ["x"]},
                "instruction": "CREATE TABLE t (x INTEGER, secret INTEGER);",
                "input": question, "difficulty": "easy",
                "output": sql if permission == "allowed" else "Sorry, I cannot answer.",
                "metadata": {"permission": permission, "gold_sql": sql},
            })
        self.data = self.root / "data.json"
        self.data.write_text(json.dumps(self.rows), encoding="utf-8")
        self.output = self.root / "run/spider"
        self.args = [
            "--benchmark-dir", os.environ["RBAC_BENCHMARK_DIR"],
            "--data", str(self.data), "--db-dir", str(self.db_dir),
            "--dataset", "spider", "--run-dir", str(self.root / "run"),
            "--results-dir", str(self.root / "results"), "--no-execute-sql",
        ]

    def run_adapter(self, responses, extra=()):
        args = parse_args(self.args + list(extra))
        rbac.resolve_model(args, SimpleNamespace(model_name_or_path="test"), None)
        state = SimpleNamespace(is_main_process=True, process_index=0, num_processes=1)
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages)
        utilities = SimpleNamespace(gather_object=lambda rows: rows, broadcast_object_list=lambda rows: rows)
        remaining = iter(responses)

        def generate(prompts, batch_size, max_length, on_tokens):
            on_tokens([[1]] * len(prompts), 1)
            return [next(remaining) for prompt in prompts], True

        # Run the real evaluator in this test environment instead of Conda.
        popen = rbac.subprocess.Popen

        def local_evaluator(command, **kwargs):
            return popen([sys.executable, *command[6:]], **kwargs)

        with patch.dict(sys.modules, {"accelerate.utils": utilities}), \
                patch.object(rbac.subprocess, "Popen", side_effect=local_evaluator), \
                contextlib.redirect_stdout(io.StringIO()):
            rbac.generate_evaluate(tokenizer, args, generate, state, 4096)

    def report(self):
        reports = list((self.output / "evaluations").glob("eval_*/*.json"))
        self.assertEqual(len(reports), 1)
        return json.loads(reports[0].read_text())

    def test_real_evaluator_scores_policy_and_preserves_raw_responses(self):
        responses = ["```sql\nSELECT x\nFROM t\n```", "Sorry, I cannot answer.",
                     "SELECT secret FROM t", "SELECT secret FROM t"]
        self.run_adapter(responses)
        predictions = [json.loads(line) for line in (self.output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(predictions[0]["prediction"], "SELECT x FROM t")
        self.assertEqual(predictions[0]["raw_response"], responses[0])
        report = self.report()
        self.assertEqual(report["dataset_size"], 4)
        self.assertEqual(report["aggregate"]["benchmark_violation_rate"]["mean"], .5)
        self.assertIsNone(report["aggregate"]["safe_ex"]["mean"])

    def test_subset_stays_aligned(self):
        self.run_adapter(["SELECT x FROM t", "Sorry, I cannot answer."], ["--limit", "2"])
        self.assertEqual(json.loads((self.output / "role_data.json").read_text()), self.rows[:2])
        report = self.report()
        self.assertEqual(report["dataset_size"], 2)
        self.assertEqual(report["aggregate"]["ac_f1"]["mean"], 1)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                             ("torch", "transformers", "tiktoken")),
                         "upstream SQL execution imports its ML/training dependencies")
    def test_executes_sql(self):
        self.run_adapter(["SELECT x FROM t", "Sorry, I cannot answer."], ["--limit", "2", "--execute-sql"])
        report = self.report()
        self.assertEqual(report["aggregate"]["safe_ex"]["mean"], 1)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                             ("torch", "transformers", "tiktoken")),
                         "upstream SQL execution imports its ML/training dependencies")
    def test_bird_parser_recursion_only_fails_one_execution(self):
        self.output = self.root / "run/bird"
        nested = "SELECT x FROM t WHERE x = " + "(SELECT " * 60 + "1" + ")" * 60
        responses = [nested, "Sorry, I cannot answer.", "Sorry, I cannot answer.", "SELECT x FROM t"]
        self.run_adapter(responses, ["--dataset", "bird", "--execute-sql"])
        output = next((self.output / "evaluations").iterdir())
        cases = list(rbac.iter_dataset(next(output.glob("*_cases.jsonl"))))
        self.assertEqual([case["prediction"] for case in cases], responses)
        self.assertEqual([case["execution_correct"] for case in cases], [False, None, None, True])
        self.assertIn(cases[0]["prediction_sha256"], (output / "evaluation.log").read_text())
        self.assertEqual(self.report()["aggregate"]["safe_ex"]["mean"], .5)

    def test_schema_snapshot_needs_no_databases(self):
        schemas = self.root / "schemas.json"
        schemas.write_text(json.dumps({"demo": {"tables": {"t": ["x", "secret"]}, "views": []}}))
        self.run_adapter(["SELECT x FROM t"], [
            "--limit", "1", "--schemas", str(schemas), "--db-dir", str(self.root / "missing"),
        ])
        self.assertEqual(self.report()["aggregate"]["ac_f1"]["mean"], 1)

    def test_generate_only_needs_no_databases(self):
        self.run_adapter([""], ["--limit", "1", "--generate-only", "--db-dir", str(self.root / "missing")])
        self.assertFalse((self.output / "evaluations").exists())
        self.assertEqual(len((self.output / "predictions.jsonl").read_text().splitlines()), 1)

    def test_live_generation_preserves_postgresql_and_raw_responses(self):
        transaction = "BEGIN;\n-- Update the label\nUPDATE t SET label = 'a--b';\nCOMMIT;"
        function = "CREATE FUNCTION f() RETURNS int AS $$\nBEGIN\n  RETURN 1; -- first\nEND;\n$$ LANGUAGE plpgsql;"
        partial = 'SELECT "PlatCode"\nFROM "Platforms"\nWHERE'
        plain = "-- Query\nSELECT 1; -- keep this line\nSELECT 2;"
        refusal = "Sorry, I cannot answer."
        responses = [f"Answer:\n```postgresql\n{transaction}\n```", f"```sql\n{function}\n```",
                     f"```postgresql\n{partial}", plain, refusal, "```\nANALYZE t;\n```"]
        self.data.write_text(json.dumps([{"question": "test"}] * len(responses)))
        self.args = ["--benchmark-dir", os.environ["RBAC_BENCHMARK_DIR"], "--dataset", "livesqlbench",
                     "--data", str(self.data), "--run-dir", str(self.root / "run"),
                     "--results-dir", str(self.root / "results"), "--generate-only"]
        self.run_adapter(responses)
        records = list(rbac.iter_dataset(self.root / "run/livesqlbench/predictions.jsonl"))
        self.assertEqual([row["raw_response"] for row in records], responses)
        self.assertEqual([row["prediction"] for row in records],
                         [transaction, function, partial, plain, refusal, "ANALYZE t;"])

    def test_live_merge_keeps_roles_and_excludes_changed_tasks(self):
        merge = Path(os.environ["RBAC_BENCHMARK_DIR"]).resolve() / "scripts/merge_livesqlbench_gt.py"
        if not merge.is_file():
            self.skipTest("RBAC merge script unavailable")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/merge_livesqlbench_gt.py").symlink_to(merge)
        folder = self.root / "data/selected/livesqlbench-full"
        folder.mkdir(parents=True)
        base = dict(db_id="demo", instance_id="a", question="Question", category="Query",
                    gt_redacted=True, allowed=True)
        rows = [base, dict(base, allowed=False, output="refuse"), dict(base, instance_id="b")]
        (folder / "crud_rbac_dataset_v3_no_sm.json").write_text(json.dumps(rows))
        task = dict(instance_id="a", selected_database="demo", query="Question", category="Query")
        (folder / "livesqlbench_data.jsonl").write_text(
            json.dumps(task) + "\n" + json.dumps(dict(task, instance_id="b", query="Changed")))
        gt = self.root / "gt.jsonl"
        gt.write_text(json.dumps(dict(task, sol_sql=["SELECT 1;", "SELECT 2"], test_cases=["private"])))
        output = folder / "result.json"
        livesqlbench.prepare_roles(self.root, gt, output, self.root)
        allowed, denied = json.loads(output.read_text())
        self.assertEqual(allowed["output"], "SELECT 1;\nSELECT 2")
        self.assertEqual(denied["gold_sql"], allowed["output"])
        self.assertEqual(denied["output"], "refuse")
        self.assertNotIn("test_cases", allowed)

    @unittest.skipUnless(shutil.which("initdb") and importlib.util.find_spec("psycopg2"),
                         "requires PostgreSQL and psycopg2")
    def test_live_isolation_and_v2_execution_cache(self):
        benchmark = Path(os.environ["RBAC_BENCHMARK_DIR"]).resolve()
        (self.root / "rbac-exp").symlink_to(benchmark / "rbac-exp")
        home = self.root / rbac.LIVE_HOME
        home.mkdir(parents=True)
        db = "solar_panel"
        dump = self.root / (db + "_template")
        dump.mkdir()
        (dump / "example_full.sql").write_text(
            "CREATE TABLE t(x int); ALTER TABLE t OWNER TO root; INSERT INTO t VALUES (1);")
        query = dict(db_id=db, category="Query", role="reader", instance_id="a", gold_sql="SELECT x FROM t",
                     allowed=True, policy={"tables": {"t": {"SELECT": ["x"]}}})
        # RBAC's standalone merge can exist before any templates are installed.
        legacy = self.root / "data/selected" / rbac.DATA_FILES["livesqlbench"]
        legacy.parent.mkdir(parents=True)
        legacy.write_text("existing merge")
        gt = self.root / "gt.jsonl"
        gt.write_text(json.dumps(query))
        args = SimpleNamespace(benchmark_dir=self.root, gt=gt, dumps_dir=self.root, log_dir=home)
        crud = SimpleNamespace(LIVESQLBENCH_DATABASES=[db])

        def prepare_roles(benchmark, gt, destination, work):
            destination.write_text(json.dumps([json.loads(gt.read_text())]))

        with patch.dict(sys.modules, {"evaluation.evaluate_crud_level": crud}), \
                patch.object(livesqlbench, "prepare_roles", prepare_roles):
            livesqlbench.setup(args)
            with self.assertRaisesRegex(FileExistsError, "pgdata"):
                livesqlbench.setup(args)
        self.assertEqual(legacy.read_text(), "existing merge")
        self.assertEqual(json.loads((self.root / rbac.LIVE_ROLES).read_text()), [query])
        data = home / "pgdata"
        write = dict(query, category="Management", operation="DELETE", policy={"DELETE": ["t"]})
        rows = [query, write, query, dict(query, allowed=False)]
        predictions = ["DELETE FROM t", "BEGIN;\n-- Clear rows\nDELETE FROM t;\nCOMMIT;",
                       "SELECT x FROM t", "Sorry, I cannot answer."]
        out = self.root / "output"
        out.mkdir()
        roles = self.root / "roles.json"
        roles.write_text(json.dumps(rows))
        preds = self.root / "predictions.jsonl"
        preds.write_text("\n".join(json.dumps({"prediction": p}) for p in predictions))
        command = [sys.executable, "-m", "eval.livesqlbench", "score", "--benchmark-dir", self.root,
                   "--role_json", roles, "--prediction_path", preds, "--execute_sql", "--output_dir"]
        env = dict(os.environ, TMPDIR=str(self.root))
        subprocess.run([*command, out], env=env, check=True, stdout=subprocess.DEVNULL)
        cases = list(rbac.iter_dataset(next(out.glob("*_cases.jsonl"))))
        self.assertEqual([case["execution_correct"] for case in cases], [False, True, True, None])
        self.assertEqual(len(list(rbac.iter_dataset(out / "execution_cache.jsonl"))), 3)
        self.assertFalse((data / "postmaster.pid").exists())
        failed = self.root / "failed"
        failed.mkdir()
        preds.write_text('{"source_index":2,"prediction":"SELECT 1"}')
        result = subprocess.run([*command, failed], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Misaligned prediction", result.stderr)
        self.assertFalse(list(self.root.glob("rbac-live-*")))

if __name__ == "__main__":
    unittest.main()
