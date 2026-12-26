#!/usr/bin/env bash
# Run once from the project root. Only public data is downloaded.
set -euo pipefail
umask 077
benchmark="${RBAC_BENCHMARK_DIR:-../RBAC-Text2SQL-Benchmark}"
env_name="${RBAC_EVALUATION_ENV:-rolesql}"
conda_exe="${CONDA_EXE:-conda}"
if [[ $# -eq 0 || "$1" == "--help" ]]; then
    echo "Usage: bash scripts/setup_livesqlbench.sh --gt FILE.jsonl [--dumps-dir DIR]"
    exit 0
fi
if [[ ! -f "$benchmark/scripts/merge_livesqlbench_gt.py" ]]; then
    echo "Set RBAC_BENCHMARK_DIR to a checkout containing scripts/merge_livesqlbench_gt.py" >&2
    exit 1
fi
logs="$benchmark/data/livesqlbench-full-postgresql/logs"
mkdir -p "$logs"
log=$(mktemp "$logs/setup_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")
echo "Setup log: $log"
run=("$conda_exe" run --no-capture-output -n "$env_name")
{
    if ! "${run[@]}" bash -c 'if [[ -x "$CONDA_PREFIX/bin/postgres" ]]; then "$CONDA_PREFIX/bin/postgres" --version; fi' |
         grep -q 'PostgreSQL) 17\.'; then
        "$conda_exe" install -y -n "$env_name" -c conda-forge postgresql=17
    fi
    if ! "${run[@]}" python -c "import psycopg2"; then
        "${run[@]}" python -m pip install psycopg2-binary
    fi
    "${run[@]}" python -u -m eval.livesqlbench setup --benchmark-dir "$benchmark" --log-dir "$logs" "$@"
} 2>&1 | tee -a "$log"
