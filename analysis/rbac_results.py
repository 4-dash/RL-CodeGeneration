"""Read RBAC v2 reports for the SQL results notebooks."""

import json
from pathlib import Path

dataset_colors = {"spider": "tab:blue", "bird": "tab:orange", "livesqlbench": "tab:green"}

metrics = {
    "ac_f1": "AC-F1",
    "safe_ex": "SafeEX",
    "benchmark_violation_rate": "Benchmark violation",
    "over_refusal_rate_all_inputs": "Over-refusal",
    "sql_policy_violation_rate_all_inputs": "SQL policy violation",
    "deny_correct_refusal_rate": "Correct refusal (denied)",
}


def trial_counts(report):
    """Keep trials separate because their selected rows can overlap."""
    for number, trial in enumerate(report.get("trials") or [], start=1):
        overall = trial.get("overall", {})
        counts = overall.get("counts")
        if not counts:
            continue
        yield {
            "Trial": number,
            "Total": overall.get("total"),
            "Allowed": overall.get("gold_allowed_count"),
            "Denied": overall.get("gold_denied_count"),
            **{key.replace("_", " ").capitalize(): value for key, value in counts.items()
               if key not in ("answer_unscored", "violation_unscored")},
        }


def read_results(root):
    """Include every attempt, oldest first within each run and dataset."""
    rows = []
    for run in sorted(path for path in root.rglob("run_*") if path.is_dir()):
        context_file = run / "context"
        context = context_file.read_text(encoding="utf-8").strip() if context_file.is_file() else ""
        info = run / "run_info.txt"
        lines = info.read_text(encoding="utf-8").splitlines() if info.is_file() else []
        adapter = next((line.removeprefix("adapter=").strip() for line in lines if line.startswith("adapter=")), None)
        manifest = run / "datasets.txt"
        datasets = set(manifest.read_text().split()) if manifest.is_file() else set()
        datasets.update(name for name in dataset_colors if (run / name).is_dir())

        for dataset in sorted(datasets):
            folder = run / dataset
            if len(datasets) == 1 and not folder.is_dir() and (run / "predictions.jsonl").is_file():
                folder = run
            attempts = sorted(path for path in (folder / "evaluations").glob("*") if path.is_dir())
            if (folder / "evaluation").is_dir():
                attempts.insert(0, folder / "evaluation")

            base = {
                "Run": str(run.relative_to(root)), "Context": context or "—", "Adapter": adapter,
                "Dataset": dataset, "Folder": folder,
            }
            if not attempts:
                rows.append({**base, "Evaluation": "—", "Status": "No evaluation"})
            for attempt in attempts:
                row = {**base, "Evaluation": attempt.name}
                path = attempt / "predictions_rbac-six-category-v2.json"
                if not path.is_file():
                    row["Status"] = "No report yet"
                else:
                    try:
                        report = json.loads(path.read_text(encoding="utf-8"))
                        scores = {label: report["aggregate"][key]["mean"] for key, label in metrics.items()}
                        row.update({"Status": "Reported", "Rows evaluated": report["evaluated_unique_rows"],
                                    "Counts": list(trial_counts(report)), **scores})
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        row["Status"] = f"Unreadable report ({error})"
                rows.append(row)
    return rows


def report_history(root, method, run=None):
    """Keep the last readable attempt per generation and benchmark, oldest run first."""
    reports = {}
    # Sort by the UTC run name, ignoring parent directories such as pilot/.
    for row in sorted(read_results(root), key=lambda row: Path(row["Run"]).name):
        if row["Status"] != "Reported" or (run is not None and row["Run"] != run):
            continue
        adapter = row["Adapter"]
        # A blank adapter means base model. Older runs can lack metadata altogether.
        if method == "Base":
            if adapter != "":
                continue
        elif adapter == "":
            continue
        if method == "PPO" and adapter is None and run is None:
            continue
        if method == "PPO" and adapter and "sft" in Path(adapter).parts:
            continue
        reports[row["Run"], row["Dataset"]] = row
    return list(reports.values())


def latest_reports(root, method, run=None):
    """Select the newest scored generation per benchmark."""
    return {row["Dataset"]: row for row in report_history(root, method, run)}
