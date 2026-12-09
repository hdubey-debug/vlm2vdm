#!/usr/bin/env bash
# Re-run every number script of paper/verify, then merge, tabulate and lint (INTERFACE.md section 6).
#   bash paper/verify/run_all.sh        (from any directory; computations run on a compute node via srun)
# Order: public_numbers, config_numbers, selection_numbers, then the other coders' fullclip_temp, bench_tables,
# bench_facts and bench_checks when present (plus any other bench_*.py with a main guard), then the figure and audit
# scripts (figure_numbers, lora_numbers, addendum_numbers, dataset_audit, diversity_audit; they read the bench grids and
# numbers), then build_verified_numbers, make_tables, check_terms and this coder's tests. Exits non-zero at the
# first failure; every step logs to paper/verify/logs/<step>_<stamp>.log. Fails too if a project __pycache__ changed.
set -euo pipefail
shopt -s nullglob
VERIFY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY/../.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
STAMP="$(date +%Y%m%dT%H%M%S)"
LOGS="$VERIFY/logs"
mkdir -p "$LOGS" "$VERIFY/out"
SRUN=(srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90)
SRUN_BIG=(srun --partition=compute --exclude='compute[005-007]' -c 16 --mem=64G -t 90)   # diversity_audit.py
PY=(/usr/bin/python3 -B)

pycache_state() { ls -la vcdm_typed/__pycache__ vlm2vcdm/__pycache__ film15_eval/__pycache__ vcdm_lora/__pycache__ \
    benchmark/tools/__pycache__ 2>/dev/null || true; }
BEFORE="$(pycache_state)"

run() {
  local name=$1; shift
  local log="$LOGS/${name}_${STAMP}.log"
  echo "== $name -> ${log#$ROOT/}"
  if ! "$@" > "$log" 2>&1; then
    echo "FAILED: $name (log ${log#$ROOT/}); last lines:"
    tail -25 "$log"
    exit 1
  fi
}

scripts=(public_numbers.py config_numbers.py selection_numbers.py)
# the other coders' scripts in their documented order (bench_checks reads bench_tables' output; bench_common is a
# module, not a script); any other bench_*.py with a main guard is appended so a new script is not skipped silently
ORDERED=(fullclip_temp.py bench_tables.py bench_facts.py bench_checks.py)
for s in "${ORDERED[@]}"; do [ -f "$VERIFY/$s" ] && scripts+=("$s"); done
for s in "$VERIFY"/bench_*.py; do
  b="$(basename "$s")"
  case " ${ORDERED[*]} " in *" $b "*) continue ;; esac
  if grep -q '__name__ == "__main__"' "$s"; then echo "note: unlisted script $b appended"; scripts+=("$b"); fi
done
# SPEC_PHASE1_VERIFY.md (2026-12-08): after the bench scripts, whose grids and numbers these read
scripts+=(figure_numbers.py lora_numbers.py addendum_numbers.py dataset_audit.py diversity_audit.py)
for s in "${scripts[@]}"; do
  if [ "$s" = diversity_audit.py ]; then srun_=("${SRUN_BIG[@]}"); else srun_=("${SRUN[@]}"); fi
  run "${s%.py}" "${srun_[@]}" env PYTHONDONTWRITEBYTECODE=1 "${PY[@]}" "paper/verify/$s"
done
run build_verified_numbers "${PY[@]}" paper/verify/build_verified_numbers.py
run make_tables "${PY[@]}" paper/verify/make_tables.py
run check_terms "${PY[@]}" paper/verify/check_terms.py
run tests_coder_p "${PY[@]}" -m pytest -p no:cacheprovider -q paper/verify/tests/test_build_verified_numbers.py \
    paper/verify/tests/test_make_tables_and_terms.py

if [ "$(pycache_state)" != "$BEFORE" ]; then
  echo "FAILED: a project __pycache__ directory changed during the run"
  exit 1
fi
# (grep -c exits 1 when it counts nothing; that is the good case, so it must not end the script under pipefail)
n_missing="$(grep -c "missing id" "$LOGS/make_tables_${STAMP}.log" || true)"
echo "table cells rendered as -- for a missing id: $n_missing (listed in ${LOGS#$ROOT/}/make_tables_${STAMP}.log)"
echo "all steps passed ($STAMP)"
