"""Tests of Coder F1's benchmark helpers (paper/verify/bench_common.py, bench_checks.py).

Each test encodes a rule the paper's numbers depend on: an entry that leaks a code alias or lacks a valid interval
must be refused before it reaches VERIFIED_NUMBERS.md; the yes-rate, twin and promise counts must use the stated
decision and tie rules; the unified ECE must be the project's equal-width function, not the benchmark's equal-mass one.
Run on a compute node:
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m pytest -q -p no:cacheprovider paper/verify/tests/test_bench_f1.py
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import bench_common as bc  # noqa: E402


def _ok(**kw):
    base = dict(id_="bench.choice.direct.pool016.log_loss", value=1.6, paper_term="direct readout, Choice, log loss",
                source="film15_eval/results/preds_choice.npz", script="paper/verify/bench_tables.py",
                recipe="mean of -log p(label)", status="measured", section="Table 3")
    base.update(kw)
    return bc.make_entry(**base)


# ---------------------------------------------------------------- the entry schema (INTERFACE §1, §4)

def test_entry_has_exactly_the_interface_fields():
    e = _ok()
    assert set(e) == {"id", "value", "n", "k", "ci95", "ci_unit", "paper_term", "source", "source_keys", "script",
                      "recipe", "status", "section", "tree_value", "note"}


@pytest.mark.parametrize("bad_id", ["bench.choice.full_d.accuracy", "bench.noul.direct.f0.accuracy",
                                    "bench.film15.items", "bench.choice.D_s3.pool016.log_loss"])
def test_entry_refuses_code_aliases_in_id(bad_id):
    # a banned alias in an id would fail the term lint and leak lab vocabulary into the paper
    with pytest.raises(ValueError):
        _ok(id_=bad_id)


@pytest.mark.parametrize("bad_term", ["T_global, Choice", "Noul pooled", "Exp 2 LoRA", "matched readout+T",
                                      "16f (full_d)"])
def test_entry_refuses_code_aliases_in_paper_term(bad_term):
    with pytest.raises(ValueError):
        _ok(paper_term=bad_term)


def test_aliases_are_allowed_in_source_recipe_and_note():
    e = _ok(source_keys="p__D_s3; view full_d", recipe="T_global on full_d rows", note="film15 run A")
    assert e["source_keys"].startswith("p__D_s3")


def test_entry_refuses_bad_values_statuses_and_intervals():
    with pytest.raises(ValueError):
        _ok(value=float("nan"))
    with pytest.raises(ValueError):
        _ok(value=True)                      # a bool is not a number here
    with pytest.raises(ValueError):
        _ok(status="exploratory")
    with pytest.raises(ValueError):
        _ok(ci95=[0.1, 0.2])                 # an interval needs its resampling unit
    with pytest.raises(ValueError):
        _ok(ci95=[0.3, 0.2], ci_unit="clip")  # reversed
    with pytest.raises(ValueError):
        _ok(n=10, k=11)                      # a share's numerator cannot exceed its denominator


def test_entry_converts_numpy_scalars_to_plain_json_numbers():
    e = _ok(value=np.float64(1.25), n=np.int64(6028), ci95=[np.float64(1.2), np.float64(1.3)], ci_unit="clip")
    assert type(e["value"]) is float and type(e["n"]) is int and all(type(x) is float for x in e["ci95"])
    json.dumps(e)


def test_numbers_file_refuses_duplicate_ids(tmp_path):
    e = _ok()
    with pytest.raises(ValueError):
        bc.write_entries(str(tmp_path / "x_numbers.json"), [e, dict(e)])


def test_a_script_cannot_add_the_same_id_twice():
    # one owner per id: a second add (numbers file or grid) would let two values of one number disagree silently
    col = bc.Collector("bench_tables")
    col.add("bench.choice.headA.f8.bias", 0.01, "Head A, Choice, 8f, signed bias", "r", "measured", "§5.3", "src")
    with pytest.raises(ValueError):
        col.add("bench.choice.headA.f8.bias", 0.01, "Head A, Choice, 8f, signed bias", "r", "measured", "§5.3",
                "src", grid=True)


def test_unsourced_tree_number_carries_the_match_flag_the_merger_expects():
    e = _ok(value=None, unsourced=True, tree_value="0.83")
    assert e["value"] is None and e["match"] == "unsourced"
    with pytest.raises(ValueError):
        _ok(value=None)                      # a missing value is only allowed for an unsourced tree number


def test_entries_pass_the_mergers_own_validator():
    # Coder P's merger refuses what vn_common.check_entry refuses; our entries must pass it, unsourced ones included
    good = [_ok(), _ok(id_="bench.yesno.kllora_minus_mheadD.pool016.log_loss", value=-0.01, ci95=[-0.02, 0.0],
                       ci_unit="clip"), _ok(id_="bench.score.label0.n_items", value=None, unsourced=True,
                                            tree_value="191")]
    assert bc.merger_check(good) == []
    hyphen = dict(_ok(), id="bench.choice.pool0-16.log_loss")
    assert len(bc.merger_check([hyphen])) == 1


def test_every_entry_is_filed_under_one_section_the_merger_groups():
    # the merger files entries by their exact section ("§5.3" or "Table 3" -> §5.3/Table 3, "S4..." -> S4 checks);
    # a list of places such as "Table 3; §5.3" would land under "Other" in VERIFIED_NUMBERS.md
    import importlib.util
    spec = importlib.util.spec_from_file_location("bvn", os.path.join(bc.VERIFY, "build_verified_numbers.py"))
    bvn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bvn)
    col = bc.Collector("bench_checks")
    col.add("bench.choice.direct.f16.op_order.accuracy", 0.5, "t", "r", "post hoc", "C5", "src")
    col.add("bench.score.direct.f30.mean_argmax", 1.9, "t", "r", "post hoc", "C7; §5.3", "src")
    # a number the tree cites is filed where the tree prints it first
    col.add("bench.score.direct.f30.mean_expected", 1.908, "t", "r", "post hoc", "C7; §5.3", "src")
    tab = bc.Collector("bench_tables")
    tab.add("bench.choice.direct.f4.bias", 0.1, "t", "r", "measured", "Table 3; §5.3", "src")
    got = [e["section"] for e in col.entries + tab.entries]
    assert got == ["S4 (C5)", "S4 (C7)", "§5.3/Table 3", "§5.3/Table 3"]
    assert [bvn.section_group(s) for s in got] == ["S4 checks", "S4 checks", "§5.3/Table 3", "§5.3/Table 3"]


def test_tree_value_is_attached_from_the_tree_map():
    col = bc.Collector("bench_tables")
    col.add("bench.choice.direct.f0.accuracy", 0.4088, "direct readout, Choice, 0f, accuracy", "r", "measured",
            "§5.3", "src", n=1507, k=616)
    e = col.entries[0]
    # the tree prints this number in §4.3, §5.3 and §6.2: the entry is filed under the first
    assert e["tree_value"] == "0.409" and e["section"] == "§4.3"


# ---------------------------------------------------------------- the post hoc metrics

def test_unified_ece_is_eval_typed_equal_width_not_the_benchmark_equal_mass():
    # 10 rows at confidence 0.95 (all right) and 10 at 0.55 (half right): equal-width puts them in 2 bins
    conf = np.r_[np.full(10, 0.95), np.full(10, 0.55)]
    p = np.c_[1 - conf, conf]
    y = np.r_[np.ones(10, int), np.r_[np.ones(5, int), np.zeros(5, int)]]
    m = bc.extra_metrics("noul", p, y)
    rs = bc.et.row_scores(p, y, "noul")
    assert m["ece"] == bc.et.ece(rs["conf"], rs["correct"])
    assert m["ece"] == pytest.approx(0.5 * 0.05 + 0.5 * 0.05)


def test_confidence_one_falls_in_the_last_equal_width_bin():
    p = np.array([[0.0, 1.0], [0.0, 1.0]])
    m = bc.extra_metrics("noul", p, np.array([1, 0]))
    assert m["ece"] == pytest.approx(0.5)


def test_yes_rate_counts_a_tie_as_yes_like_the_accuracy_rule():
    # p(yes) = 0.5 is decided "yes" by eval_typed.decisions (a tie goes to the later candidate)
    p = np.array([[0.5, 0.5], [0.6, 0.4], [0.2, 0.8], [0.7, 0.3]])
    m = bc.extra_metrics("noul", p, np.array([1, 0, 1, 0]))
    assert m["yes_rate"] == pytest.approx(0.5)


def test_printed_match_uses_the_printed_precision():
    assert bc.printed_match(0.40876, "0.409")
    assert bc.printed_match(0.6494, "65%")
    assert not bc.printed_match(0.8469, "88%")
    assert bc.printed_match(-0.0836, "-0.084")
    assert bc.printed_match(1.40149, "1.401")
    assert bc.printed_match(2949, "2,949")
    assert bc.printed_match(0.83, "0.83")


def test_extremes_names_the_cells_that_give_each_endpoint():
    lo, hi = bc.extremes({"Head A, 4f": 0.118, "Head D, 4f": 0.093, "KL-LoRA, 4f": 0.0895})
    assert lo == ("KL-LoRA, 4f", 0.0895) and hi == ("Head A, 4f", 0.118)


# ---------------------------------------------------------------- post hoc check rules (bench_checks.py)

def test_clips_per_structure_count_each_clip_once_and_only_where_it_has_that_structure():
    # Table 1 cites, per structure, the clips that carry at least one item of that structure, not the 500 in total
    import bench_facts as bf
    items = [{"clip_id": "c1", "primitive": "noul"}, {"clip_id": "c1", "primitive": "noul"},
             {"clip_id": "c1", "primitive": "choice"}, {"clip_id": "c2", "primitive": "noul"},
             {"clip_id": "c3", "primitive": "score"}]
    got = bf.clips_by_structure(items)
    assert {t: sorted(c) for t, c in got.items()} == {"noul": ["c1", "c2"], "choice": ["c1"], "score": ["c3"]}


def test_twin_counts_use_strict_higher_and_report_ties_separately():
    import bench_checks as bk
    p_true = np.array([0.9, 0.5, 0.3, 0.6])
    p_false = np.array([0.2, 0.5, 0.4, 0.55])
    c = bk.twin_counts(p_true, p_false)
    assert c["true_higher"] == 2 and c["ties"] == 1
    assert c["yes_both"] == 2          # (0.5, 0.5) and (0.6, 0.55): both decided yes (a tie at 0.5 is yes)
    assert c["no_both"] == 1           # (0.3, 0.4): both decided no
    assert c["both_right"] == 1        # only (0.9, 0.2)


def test_promise_slab_includes_rows_exactly_at_the_threshold():
    import bench_checks as bk
    conf = np.array([0.9, 0.89999, 0.95, 0.5])
    correct = np.array([1.0, 1.0, 0.0, 1.0])
    s = bk.promise(conf, correct, 0.9)
    assert (s["n_rows"], s["k_right"]) == (2, 1)
    assert s["accuracy"] == pytest.approx(0.5) and s["mean_conf"] == pytest.approx(0.925)
