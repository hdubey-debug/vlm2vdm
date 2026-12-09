# verification/

How every number in the paper was checked. `VERIFIED_NUMBERS.md` lists each reported number with its id, value,
95 % confidence interval where one exists, status (measured, config, post hoc) and the script and source file that
produced it. The scripts recompute every entry from the stored run outputs, merge them, generate the LaTeX tables
and lint the paper's terms; the figure scripts draw every figure from the same numbers.

Archived as run; paths are relative to the original project layout, so the scripts need the original run outputs,
which are not part of this release (the per-row predictions are released in the Model Zoo).

| Path | Contents |
|---|---|
| `VERIFIED_NUMBERS.md` | The audited numbers, one row per id (verbatim copy). |
| `verify/INTERFACE.md`, `verify/EXPECTATIONS_CPU_CHECKS_20261206.md` + `.sha256` | The contract of the verification scripts and the expectations frozen before they ran (hash still matches). |
| `verify/*_numbers.py`, `verify/bench_*.py`, `verify/fullclip_temp.py`, `verify/dataset_audit.py` | The number scripts (CPU). |
| `verify/build_verified_numbers.py`, `verify/make_tables.py`, `verify/check_terms.py` | Merge, table generation and term lint. |
| `verify/run_all.sh`, `verify/run_bench_f1.sh` | The original run order. |
| `verify/tests/` | Tests of the verification scripts. |
| `figures/*.py`, `figures/vdmfig/`, `figures/tests/` | Figure scripts, their shared style and helpers, and their tests. |

Run order (from `verify/run_all.sh`): the number scripts, then `build_verified_numbers.py`, `make_tables.py`,
`check_terms.py` and the tests; the figure scripts read the merged numbers afterwards.

Not included: the clip-selection scripts (`verify/run_all.sh` still names `selection_numbers.py` and
`diversity_audit.py`, which are omitted), generated outputs, logs, figure files, fonts and stills.

Edited in this copy (no logic change): absolute project paths in docstrings and in `verify/INTERFACE.md` became
`<project root>`. One logic change: in `verify/phase1_common.py`, `verify/tests/test_phase1_numbers.py` and
`figures/check_figs.py` an internal tool name was removed from the name-leak guards' search lists, which narrows
those guards (they still check the rest of their lists).
