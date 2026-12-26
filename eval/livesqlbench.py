"""Prepare LiveSQLBench once and supply PostgreSQL execution results to RBAC v2."""

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from urllib.request import urlretrieve
from zipfile import ZipFile

from eval.rbac import DATA_FILES, LIVE_HOME, iter_dataset

DUMPS_URL = "https://drive.usercontent.google.com/download?id=1V9SFIWebi27JtaDUAScG1xE9ELbYcWLR&export=download&confirm=t"
DUMPS_SHA256 = "ee56ce91fffd23fd7946b649c3bfceb342c900348e9b63ad697b02314357fb15"


def public_file(path, url):
    if not path.is_file():
        print(f"Downloading {path.name}")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            download = Path(tmp) / path.name
            urlretrieve(url, download)
            download.replace(path)
    return path


def prepare_roles(benchmark, gt, destination, work):
    """Use RBAC's join, with explicit SQL strings. 'query' is natural language."""
    relative = DATA_FILES["livesqlbench"].replace(".gt.json", ".json")
    public_dir = benchmark / "data/selected"
    roles = public_file(public_dir / relative,
                        f"https://huggingface.co/datasets/sharkiefff/RBAC-Text2SQL-Benchmark/resolve/main/{relative}")
    metadata = public_file(roles.parent / "livesqlbench_data.jsonl",
                           "https://huggingface.co/datasets/birdsql/livesqlbench-base-full-v1/resolve/main/livesqlbench_data.jsonl")
    tasks = {item["instance_id"]: item for item in iter_dataset(metadata)}
    gold = {}
    for item in iter_dataset(gt):
        key = item["instance_id"]
        if not key or key in gold:
            raise ValueError(f"Missing or duplicate ground truth ID: {key!r}")
        sql = item.get("sol_sql") or item.get("gold_sql")
        if isinstance(sql, list) and all(isinstance(s, str) and s.strip() for s in sql):
            sql = ";\n".join(s.strip().rstrip(";") for s in sql)
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError(f"Missing sol_sql for {key}")
        gold[key] = sql

    normalized = work / "gold.json"
    normalized.write_text(json.dumps([{"instance_id": k, "gold_sql": v} for k, v in gold.items()]))
    merged = work / "merged.json"
    subprocess.run([sys.executable, benchmark / "scripts/merge_livesqlbench_gt.py",
                    "--rbac", roles, "--gt", normalized, "--sql-key", "gold_sql", "--out", merged], check=True)

    excluded = set()
    kept = dropped = 0
    with destination.open("x", encoding="utf-8") as out:
        out.write("[")
        for row in iter_dataset(merged):
            key = row["instance_id"]
            task = tasks.get(key)
            if not task or task["selected_database"] != row["db_id"]:
                raise ValueError(f"Missing or mismatched public task: {key}")
            if row["question"] != task["query"] or row["category"] != task["category"]:
                excluded.add(key)
                dropped += 1
                continue
            if (row.get("gt_redacted") or not row.get("gold_sql") or row["gold_sql"] != gold.get(key)
                    or type(row.get("allowed")) is not bool):
                raise ValueError(f"Invalid RBAC label or missing gold SQL for {key}")
            if kept:
                out.write(",\n")
            json.dump(row, out, ensure_ascii=False)
            kept += 1
        out.write("]")
    print(f"Kept {kept} rows. Excluded {dropped} conflicting rows for {sorted(excluded)}")
    if not kept:
        raise ValueError("No matching LiveSQLBench rows")


@contextmanager
def server(data, log):
    """Only start clusters we just initialized or copied, on an owner-only socket."""
    with tempfile.TemporaryDirectory(prefix="rbac-pg-", dir="/tmp") as socket:
        ctl = ["pg_ctl", "-D", data, "-w"]
        options = f"-c listen_addresses= -k {socket} -p 5432 -c log_min_error_statement=panic"
        print(f"Starting private PostgreSQL server. Log: {log}")
        try:
            subprocess.run([*ctl, "start", "-l", log, "-o", options], check=True)
            yield {"host": socket, "port": 5432, "user": "postgres", "password": ""}
        finally:
            if (data / "postmaster.pid").exists():
                subprocess.run([*ctl, "stop", "-m", "fast"], check=True)


def import_templates(config, dumps, databases):
    # The official dumps assign ownership to root. Keep it an unprivileged SQL role.
    import psycopg2
    from psycopg2 import sql

    with closing(psycopg2.connect(dbname="postgres", **config)) as admin:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute("CREATE ROLE root LOGIN")
            cur.execute("CREATE ROLE live_reader LOGIN")
            cur.execute("ALTER ROLE live_reader SET default_transaction_read_only = on")
            for db in databases:
                template = db + "_template"
                # The mental_health archive uses mental_healths_full.sql.
                files = list((dumps / template).glob("*_full.sql"))
                if len(files) != 1:
                    raise ValueError(f"Expected one *_full.sql in {dumps / template}")
                print(f"Importing {template}")
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(template)))
                cur.execute(sql.SQL("REVOKE TEMP ON DATABASE {} FROM PUBLIC").format(sql.Identifier(template)))
                subprocess.run(["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-h", config["host"],
                                "-p", str(config["port"]), "-U", "postgres", "-d", template,
                                "-f", files[0]], check=True, stdout=subprocess.DEVNULL)
                with closing(psycopg2.connect(dbname=template, **config)) as conn, conn.cursor() as schema:
                    schema.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
                    schema.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO live_reader")
                    schema.execute("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
                    if not schema.fetchone()[0]:
                        raise ValueError(f"Empty database: {template}")
                    conn.commit()


def setup(args):
    from evaluation.evaluate_crud_level import LIVESQLBENCH_DATABASES

    benchmark = args.benchmark_dir
    home = benchmark / LIVE_HOME
    data = home / "pgdata"
    roles = benchmark / "data/selected" / DATA_FILES["livesqlbench"]
    if not args.gt.is_file():
        raise FileNotFoundError(args.gt)
    roles.parent.mkdir(parents=True, exist_ok=True)
    if data.exists() or roles.exists():
        raise FileExistsError(f"Existing setup at {data} or {roles}. Use it directly or move it before rebuilding.")
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        work = Path(tmp)
        prepare_roles(benchmark, args.gt, work / roles.name, work)
        dumps = args.dumps_dir
        if not dumps:
            archive = public_file(home / "bird-interact-full-dumps.zip", DUMPS_URL)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != DUMPS_SHA256:
                raise ValueError("Unexpected database archive. Verify the official download and use --dumps-dir.")
            with ZipFile(archive) as z:
                for name in z.namelist():
                    if name.startswith("bird-interact-full-dumps/") and name.endswith("_full.sql"):
                        z.extract(name, work)
            dumps = work / "bird-interact-full-dumps"
        cluster = work / "pgdata"
        subprocess.run(["initdb", "-D", cluster, "-U", "postgres", "--no-locale", "-E", "UTF8",
                        "--auth-local=trust", "--auth-host=reject"], check=True)
        with server(cluster, args.log_dir / f"{work.name}_postgres.log") as config:
            import_templates(config, dumps, LIVESQLBENCH_DATABASES)
        cluster.rename(data)
        (work / roles.name).rename(roles)
    print(f"Prepared {roles} and {data}")


def execute_prediction(row, prediction, config):
    import psycopg2
    from evaluation import evaluate_crud_level as crud

    db = row["db_id"]
    if db not in crud.LIVESQLBENCH_DATABASES:
        raise ValueError(f"Unknown LiveSQLBench database: {db}")
    # Separate logins ensure even an unexpected write on a Query task cannot
    # change the template. Never run model output through the admin connection.
    if row["category"] == "Query":
        template = db + "_template"
        with closing(psycopg2.connect(dbname=template, **dict(config, user="live_reader"))) as conn:
            return crud.run_default_test_case([prediction], [row["gold_sql"]], template, conn, {})

    if row["category"] != "Management":
        raise ValueError(f"Unknown task category: {row['category']}")
    # RBAC commits statements. Require a newly created database for each write
    # instead of reusing a connection or trusting a best-effort reset.
    copies = crud.create_ephemeral_db_copies({db}, 1, config)
    if not copies.get(db):
        raise RuntimeError(f"Failed to create a clean working database for {db}")
    temporary = copies[db][0]
    try:
        with closing(psycopg2.connect(dbname=temporary, **dict(config, user="root"))) as conn:
            _, error, timeout = crud.execute_queries([prediction], temporary, conn)
            return not error and not timeout
    finally:
        crud.drop_ephemeral_dbs(copies, config)


def execution_cache(args, config):
    from evaluation import access_protocol, evaluate_protocol_v2 as v2

    predictions = v2.read_predictions(args.prediction_path)
    for index, item in enumerate(iter_dataset(args.prediction_path)):
        if isinstance(item, dict) and item.get("source_index", index) != index:
            raise ValueError(f"Misaligned prediction at row {index}")
    cache = args.output_dir / "execution_cache.jsonl"
    with cache.open("x", encoding="utf-8") as out:
        rows = zip(iter_dataset(args.role_json), predictions, strict=True)
        for index, (row, prediction) in enumerate(rows):
            gold = row.get("gold_sql")
            if row.get("gt_redacted") or not isinstance(gold, str) or not gold.strip():
                raise ValueError(f"Missing merged gold SQL at row {index}")
            if not v2.crud_refusal(prediction):
                correct = bool(prediction.strip()) and execute_prediction(row, prediction, config)
                record = {
                    "source_index": index,
                    "row_sha256": access_protocol.digest(row),
                    "prediction_sha256": hashlib.sha256(prediction.encode()).hexdigest(),
                    "gold_sql_sha256": hashlib.sha256(gold.encode()).hexdigest(),
                    "execution_correct": correct,
                }
                out.write(json.dumps(record) + "\n")
            if (index + 1) % 50 == 0 or index + 1 == len(predictions):
                print(f"Processed {index + 1}/{len(predictions)} rows")
    return cache


def score(args):
    from evaluation import evaluate_protocol_v2 as v2

    source = args.benchmark_dir / LIVE_HOME / "pgdata"
    if (source / "postmaster.pid").exists():
        raise RuntimeError(f"Refusing to copy a running PostgreSQL cluster: {source}")
    with tempfile.TemporaryDirectory(prefix="rbac-live-") as work:
        data = Path(work) / "pgdata"
        print(f"Copying prepared cluster to {data}")
        subprocess.run(["cp", "-a", "--reflink=auto", source, data], check=True)
        with server(data, args.output_dir / "postgres.log") as config:
            cache = execution_cache(args, config) if args.execute_sql else None
            v2.evaluate(args.role_json, args.prediction_path, crud=True, output_dir=args.output_dir,
                        pg_config=config, schemas=args.schemas, execution_cache=cache)
    print("Removed temporary PostgreSQL cluster")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("setup")
    prepare.add_argument("--benchmark-dir", type=Path, required=True)
    prepare.add_argument("--gt", type=Path, required=True)
    prepare.add_argument("--dumps-dir", type=Path)
    prepare.add_argument("--log-dir", type=Path, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--benchmark-dir", type=Path, required=True)
    evaluate.add_argument("--role_json", type=Path, required=True)
    evaluate.add_argument("--prediction_path", type=Path, required=True)
    evaluate.add_argument("--output_dir", type=Path, required=True)
    evaluate.add_argument("--schemas", type=Path)
    evaluate.add_argument("--execute_sql", action="store_true")
    args = parser.parse_args()
    args.benchmark_dir = args.benchmark_dir.expanduser().resolve()
    sys.path.insert(0, str(args.benchmark_dir / "rbac-exp"))
    # Keep libpq environment overrides from redirecting private cluster commands.
    for key in ("PGHOSTADDR", "PGSERVICE", "PGOPTIONS", "PGDATABASE"):
        os.environ.pop(key, None)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    if args.action == "setup":
        setup(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
