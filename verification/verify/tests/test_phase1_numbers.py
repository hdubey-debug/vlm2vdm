"""Tests of the Phase 1 figure-number helpers (paper/verify: phase1_common.py, figure_numbers.py, lora_numbers.py,
addendum_numbers.py, dataset_audit.py, diversity_audit.py; spec paper/history/2026-12-08_task8_figures/
SPEC_PHASE1_VERIFY.md).

Why these matter: every figure of the paper plots numbers from VERIFIED_NUMBERS.json. A promoted cell that is not a
verbatim copy changes a number nobody re-checked; an id owned by two files makes the merger refuse the whole build; a
reliability diagram whose bins do not give the table's ECE contradicts the table; an id that says "step 3..." or names
the embedding model fails the term lint or leaks lab vocabulary; a "fair" top-D_1 baseline that ignores the one-clip-
per-film cap compares the selection with a set it could never have chosen; a tie rule that favours the correct
option inflates the "pick the longest option" artifact; an ECE "flip" counted on ties overstates how often the binning
changes a ranking.
Run on a compute node:
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m pytest -q -p no:cacheprovider \
       paper/verify/tests/test_phase1_numbers.py
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402


def mk(id_, value=0.5, term="direct readout, Choice, log loss", **kw):
    base = dict(source="x.npz", source_keys="k", recipe="r", status="measured", section="Table 3",
                script="paper/verify/bench_tables.py")
    base.update(kw)
    return vc.entry(id_, value, term, base["source"], base["source_keys"], base["recipe"], base["status"],
                    base["section"], base["script"])


# ---------------------------------------------------------------- promotion (SPEC §1)

def test_promotion_copies_grid_cells_verbatim_and_never_steals_an_owned_id():
    grid = {"bench.choice.direct.f0.ece": mk("bench.choice.direct.f0.ece", 0.31, status="post hoc"),
            "bench.choice.direct.f4.ece": mk("bench.choice.direct.f4.ece", 0.29)}
    held = {"bench.choice.direct.f4.ece": ("bench_numbers.json", grid["bench.choice.direct.f4.ece"])}
    out, lines = pc.promote(["bench.choice.direct.f0.ece", "bench.choice.direct.f4.ece"], grid, held)
    # the promoted entry is the grid entry, field for field (status included), and a copy, not the same object
    assert out == [grid["bench.choice.direct.f0.ece"]] and out[0] is not grid["bench.choice.direct.f0.ece"]
    assert any("held by bench_numbers.json" in x for x in lines)


def test_promotion_fails_loud_on_a_needed_cell_that_no_file_holds():
    with pytest.raises(pc.AnchorError):
        pc.promote(["bench.score.headD.f8.spearman"], {}, {})


def test_promotion_skips_declared_undefined_cells_but_refuses_if_one_exists():
    out, lines = pc.promote(["bench.score.const.f0.spearman"], {}, {}, undefined=["bench.score.const.f0.spearman"])
    assert out == [] and "undefined" in lines[0]
    grid = {"bench.score.const.f0.spearman": mk("bench.score.const.f0.spearman")}
    with pytest.raises(pc.AnchorError):
        pc.promote(["bench.score.const.f0.spearman"], grid, {}, undefined=["bench.score.const.f0.spearman"])


def test_promotion_is_idempotent_because_ownership_ignores_the_scripts_own_output(tmp_path):
    e = mk("bench.choice.direct.f0.ece", 0.31)
    (tmp_path / "bench_numbers.json").write_text(json.dumps([mk("bench.choice.direct.f4.ece")]))
    (tmp_path / "figure_numbers.json").write_text(json.dumps([e]))      # a previous run of the same script
    held = pc.other_numbers(["figure_numbers.json"], out_dir=str(tmp_path))
    assert set(held) == {"bench.choice.direct.f4.ece"}
    out, _ = pc.promote(["bench.choice.direct.f0.ece"], {e["id"]: e}, held)
    assert out == [e]


def test_figure_id_list_is_explicit_unique_and_lint_clean():
    import figure_numbers as fn
    ids, undefined = fn.needed_ids()
    assert len(ids) == len(set(ids))
    assert set(undefined) <= set(ids)
    for i in ids:
        assert vc.ID_RE.match(i) and not vc.banned_in(i, case_sensitive=False)
    # the cells the figures need (SPEC §1): Yes/No yes-rate at every rung, Score n_pred0, the twin shares, ece_em
    for want in ("bench.yesno.temp1.f30.yes_rate", "bench.score.mheadD.pool016.n_pred0",
                 "bench.yesno.kllora.f4.twins_both_right.share", "bench.choice.headD.poolall.ece_em",
                 "bench.score.direct.f0.mean_expected"):
        assert want in ids
    # the oracle constant guess has no confidence ranking: those cells are declared undefined, not invented
    assert "bench.yesno.const.f16.yes_rate" in undefined and "bench.choice.const.f16.log_loss" not in undefined


# ---------------------------------------------------------------- reliability bins (SPEC §3)

def test_reliability_bins_cover_the_direct_readout_and_every_calibrated_variant():
    """SPEC §3: direct and every calibrated variant of the prediction files, so no variant a figure may show lacks its
    bins (the oracle constant guess is not a calibrated variant)."""
    import figure_numbers as fn
    assert set(fn.RELIABILITY) == set(fn.bc.VAR_ID) - {"const"}
    assert fn.RELIABILITY_TERM["Lc_s3"].startswith("constant per-level head")


def test_ece_from_reliability_bins_equals_the_projects_equal_width_ece():
    import figure_numbers as fn
    rng = np.random.default_rng(0)
    conf = np.concatenate([rng.uniform(0.25, 1.0, 5000), [1.0, 0.1, 0.2]])    # 1.0 must sit in the last bin
    correct = (rng.uniform(size=len(conf)) < conf).astype(float)
    bins = fn.et.analyze.reliability_bins(conf, correct, 10)
    assert abs(fn.ece_from_bins(bins) - fn.et.ece(conf, correct)) <= 1e-12
    assert sum(b["n"] for b in bins) == len(conf)


# ---------------------------------------------------------------- KL-LoRA curve (SPEC §4)

def test_lora_ids_say_row_never_step():
    import lora_numbers as ln
    assert ln.row_id(2500, "drift") == "train.lora.row02500.drift"
    assert not vc.banned_in(ln.row_id(2500, "drift"), case_sensitive=False)
    # why "row": the optimizer step of row 2,500 is 312, and "step 312" contains the banned "step 3"
    assert vc.banned_in("optimizer step 312", case_sensitive=False)


def test_lora_peak_drift_and_selection_follow_the_stored_rule():
    import lora_numbers as ln
    hist = [{"row": 0, "metric": 1.0, "drift": 0.0}, {"row": 2500, "metric": 0.7, "drift": 0.02},
            {"row": 5000, "metric": 0.6, "drift": 0.11}, {"row": 7500, "metric": 0.65, "drift": 0.03},
            {"row": 10000, "metric": 0.65, "drift": 0.01}]
    assert ln.peak_drift(hist) == (5000, 0.11)
    sel = ln.te.select(hist)         # the training code's own rule: drift <= 0.10, lowest metric, earliest tie
    assert sel["row"] == 7500


# ---------------------------------------------------------------- Score addendum (SPEC §5)

def test_held_out_ids_use_the_paper_dataset_names():
    import addendum_numbers as an
    assert [an.LODO[s] for s in ("S1", "S2", "S3")] == ["lsvq_lodo", "nextqa_counts_lodo", "pt_counts_lodo"]
    for v in an.HELD_OUT_VARIANTS:
        i = "pub.score.lsvq_lodo.%s.grid.log_loss" % v
        assert vc.ID_RE.match(i) and not vc.banned_in(i, case_sensitive=False)


def test_held_out_terms_read_like_the_existing_perception_test_ids():
    """The new held-out cells sit beside the existing pt_counts_lodo ids in VN and in the paper, so a reader must see
    one wording: the same set and role phrase, the same variant names (Score's 1-Temp in its ordered cumulative
    form)."""
    import addendum_numbers as an
    import public_numbers as pn
    assert an.lodo_term("S3") == "%s (%s)" % (pn.DATA_TERM["pt_counts_lodo"], pn.ROLE[("score", "pt_counts_lodo")])
    assert an.lodo_term("S1") == "LSVQ test, leave-one-dataset-out (LSVQ held out) (out-of-domain (held out))"
    assert an.TERM["temp1"] == pn.VAR_TERM["temp1"] + " (ordered cumulative form)"
    for v in ("direct", "headA", "headD"):
        assert an.TERM[v] == pn.VAR_TERM[v]
    for s in ("lsvq", "nextqa_counts", "pt_counts"):           # the in-domain cells: the existing set and role phrases
        assert "%s test" % an.SET_TERM[s] == pn.DATA_TERM[s] and an.IN_DOMAIN_ROLE[s] == pn.ROLE[("score", s)]


# ---------------------------------------------------------------- dataset audit (SPEC §6)

def test_structure_overlap_partitions_the_clips():
    import dataset_audit as da
    by = {"yesno": {"a", "b", "c", "d"}, "choice": {"a", "b", "e"}, "score": {"a", "c", "f"}}
    out = da.structure_overlap(by, ["a", "b", "c", "d", "e", "f", "g"])
    assert out["all3"] == 1 and out["yesno_choice_only"] == 1 and out["yesno_score_only"] == 1
    assert out["choice_score_only"] == 0 and out["yesno_only"] == 1 and out["choice_only"] == 1
    assert out["score_only"] == 1 and out["no_structure"] == 1
    assert out["exactly_two"] == 2 and out["exactly_one"] == 3
    assert out["all3"] + out["exactly_two"] + out["exactly_one"] + out["no_structure"] == 7


def test_longest_option_rule_breaks_ties_like_the_decision_rule_and_strictness_excludes_ties():
    import dataset_audit as da
    words = np.array([[5, 9, 9, 2],      # tie for longest between B and C: the rule picks C (later), answer B
                      [7, 3, 3, 1],      # A strictly longest, answer A
                      [4, 4, 4, 4],      # all equal: the rule picks D, answer D; not strictly longest
                      [1, 2, 3, 8]])     # D strictly longest; answer A, which is strictly shortest
    answer = np.array([1, 0, 3, 0])
    r = da.longest_option_stats(words, answer)
    assert r["rule_right"] == 2           # rows 2 and 3 (0-based 1 and 2)
    assert r["strict_longest"] == 1 and r["strict_shortest"] == 1
    assert r["n"] == 4


def test_word_counts_split_on_whitespace():
    import dataset_audit as da
    assert da.words("The man  opens\tthe door.") == 5


def test_late_start_counts_starts_at_or_after_the_last_frame():
    import dataset_audit as da
    starts = np.array([11.0, 11.974, 12.5, 3.0])
    last = np.array([11.974, 11.974, 11.974, 11.974])
    assert da.late_start_count(starts, last) == 2


def test_ece_flips_count_order_reversals_and_report_ties_apart():
    import dataset_audit as da
    table = {("yesno", "f30"): {"temp1": (0.10, 0.20), "headD": (0.12, 0.18), "direct": (0.30, 0.30)},
             ("choice", "f0"): {"temp1": (0.05, 0.05), "headD": (0.05, 0.07), "direct": (0.40, 0.41)}}
    flips, ties, n = da.ece_flips(table, ("direct", "temp1", "headD"))
    assert n == 6
    assert flips == [("yesno", "f30", "temp1", "headD")]
    assert ties == [("choice", "f0", "temp1", "headD")]


# ---------------------------------------------------------------- diversity audit (SPEC §7)

def test_fair_top_d1_takes_the_best_section_per_film_and_breaks_ties_by_pool_index():
    import diversity_audit as dv
    d1 = np.array([5.0, 9.0, 9.0, 7.0, 8.0, 1.0])
    film = np.array([0, 1, 2, 1, 3, 4])
    picks = dv.top_d1_one_per_film(d1, film, 4)
    assert picks == [1, 2, 4, 0]           # index 3 (film 1, D_1 7) is blocked by index 1 (same film)
    assert len({film[i] for i in picks}) == len(picks)


def test_cosine_summaries_use_off_diagonal_pairs_and_each_clips_nearest_other_clip():
    import diversity_audit as dv
    X = np.eye(3)
    X = np.vstack([X, [1.0, 0.0, 0.0]])    # a duplicate of row 0
    s = dv.cos_stats(X)
    assert s["n_pairs"] == 6
    assert math.isclose(s["paircos_mean"], 1.0 / 6)
    assert s["nn"].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_section_record_reproduces_the_selection_codes_d1():
    import diversity_audit as dv
    rng = np.random.default_rng(3)
    X = rng.normal(size=(15, 32))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rec = dv.section_record(X)
    _, prof = dv.sc.section_spectrum(X)
    assert rec["d1"] == prof[list(dv.sc.QS).index(1.0)]
    assert len(rec["K"]) == 15 and len(rec["eigenvalues"]) == 15
    same = np.tile(X[:1], (15, 1))
    assert math.isclose(dv.section_record(same)["d1"], 1.0, rel_tol=1e-9)       # a frozen section: one effective frame
    assert math.isclose(dv.section_record(np.eye(15))["d1"], 15.0, rel_tol=1e-9)  # orthogonal frames: all 15


def test_fig3_argument_lists_rejected_first_and_refuses_malformed_input():
    import diversity_audit as dv
    assert dv.parse_fig3("abc-_DEF123:3,zzz:7") == [("abc-_DEF123", 3), ("zzz", 7)]
    for bad in ("abc:3", "abc:3,def", "abc:x,def:2", "abc:9,def:2"):
        with pytest.raises(ValueError):
            dv.parse_fig3(bad)


def test_quantile_targets_spread_over_the_rejected_range():
    import diversity_audit as dv
    vals = np.linspace(1.0, 4.6, 1000)
    t = dv.quantile_targets(vals, 12)
    assert len(t) == 12 and all(a < b for a, b in zip(t, t[1:]))
    assert vals.min() < t[0] and t[-1] < vals.max()


def test_guard_refuses_the_embedding_model_name_anywhere_in_entries_and_figdata():
    e = mk("sel.audit.selected.vs_q1", 219.1, term="selected 500, global VS_1")
    pc.assert_clean([e], [("div_cosine.json", {"label": "section embeddings"})])
    bad = dict(e, note="section vectors from a qwen encoder")
    with pytest.raises(pc.AnchorError):
        pc.assert_clean([bad])
    with pytest.raises(pc.AnchorError):
        pc.assert_clean([e], [("div_umap.json", {"model": "Qwen2-VL"})])


def test_figdata_is_never_named_like_a_numbers_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "FIGDATA", str(tmp_path))
    with pytest.raises(pc.AnchorError):
        pc.write_all("x_numbers.json", [], figdata=[("y_numbers.json", {})])


def test_a_value_json_cannot_write_stops_the_script_before_any_file_is_written(tmp_path, monkeypatch):
    """Write-last rule: a figure file that cannot be serialized (a numpy integer, a NaN) must fail before the first
    file lands, or a rerun leaves half-new figdata next to old numbers."""
    monkeypatch.setattr(pc, "FIGDATA", str(tmp_path / "figdata"))
    monkeypatch.setattr(vc, "OUT", str(tmp_path))
    e = mk("sel.audit.selected.vs_q1", 219.1, term="selected 500, global VS_1")
    for bad in ({"row": np.int64(3)}, {"x": float("nan")}):
        with pytest.raises((TypeError, ValueError)):
            pc.write_all("x_numbers.json", [e], figdata=[("a.json", {"ok": 1}), ("b.json", bad)],
                         other_files=[("c.jpg", lambda p: open(p, "w").close())])
        fig = tmp_path / "figdata"
        assert (not fig.exists() or os.listdir(str(fig)) == []) and not (tmp_path / "x_numbers.json").exists()


def test_fig3_examples_write_the_per_section_record_into_a_directory(tmp_path):
    import diversity_audit as dv
    rng = np.random.default_rng(5)
    E = rng.normal(size=(120, 16))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rec = dv.section_record(E[30:45])
    table = {("vidA", 2): {"row": 7, "d1_table": rec["d1"], "status": "rejected", "reason": "below the D_1 floor",
                           "clip_id": None}}
    frames = [np.full((4, 6, 3), 10 * i, dtype=np.uint8) for i in range(15)]
    out = dv.fig3_example("vidA", 2, "rejected", table[("vidA", 2)], E, frames, [0.5 * i for i in range(15)],
                          str(tmp_path))
    assert out["d1"] == rec["d1"] and out["anchor_abs_diff"] == 0.0
    assert len(out["frames"]) == 15 and all(os.path.exists(os.path.join(str(tmp_path), f)) for f in out["frames"])
    with pytest.raises(pc.AnchorError):      # a D_1 that does not equal the table row is refused
        dv.fig3_example("vidA", 2, "rejected", dict(table[("vidA", 2)], d1_table=rec["d1"] + 1e-6), E, frames,
                        [0.5 * i for i in range(15)], str(tmp_path))
