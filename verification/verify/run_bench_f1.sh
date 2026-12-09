#!/bin/bash
# Coder F1's benchmark scripts, in order, each on a compute node (INTERFACE §0), one log per step in paper/verify/logs/.
#   bash paper/verify/run_bench_f1.sh            (from anywhere)
# Exits non-zero when any step fails (a failed anchor, a stopped part, a test failure).
set -u
VERIFY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$(dirname "$VERIFY")")"
cd "$PROJECT" || exit 1
SRUN=(srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90
      env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B)
TS=$(date +%Y%m%dT%H%M%S)
status=0
run() {
  local name=$1; shift
  local log="$VERIFY/logs/${name}_${TS}.log"
  echo "[$(date +%H:%M:%S)] $name -> ${log#$PROJECT/}"
  "${SRUN[@]}" "$@" > "$log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] $name exit $rc"
  [ $rc -eq 0 ] || status=1
}
run tests_bench_f1 -m pytest -q -p no:cacheprovider paper/verify/tests/test_bench_f1.py
run bench_tables paper/verify/bench_tables.py
run bench_facts paper/verify/bench_facts.py
run bench_checks paper/verify/bench_checks.py
exit $status
