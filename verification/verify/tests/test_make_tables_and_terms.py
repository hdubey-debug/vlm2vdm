"""Tests of the table generator and the term lint.

Why these matter: the tables are \\input into the paper unedited, so a missing number must show as "--" and be
reported (never a silent blank or a stale value), bold must mark the real best non-oracle log loss (ties included),
and LaTeX specials must not break compilation. The lint is the last guard against code aliases and banned words
reaching the PDF (comments included, because they are shipped in the .tex sources).
"""
import json
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_verified_numbers as bvn  # noqa: E402
import check_terms as ct  # noqa: E402
import make_tables as mt  # noqa: E402
import vn_common as vc  # noqa: E402


def entry(id_, value, status="measured", tree=None, n=None, k=None):
    e = {"id": id_, "value": value, "n": n, "k": k, "ci95": None, "ci_unit": None, "paper_term": "t " + id_,
         "source": "s", "source_keys": "k", "script": "x", "recipe": "r", "status": status, "section": "§5.2",
         "tree_value": tree, "note": ""}
    return bvn.annotate(e)


def test_missing_ids_render_as_dashes_and_are_reported():
    book = mt.Book([entry("pub.choice.nextqa.direct.grid.log_loss", 1.321112)])
    assert book.cell("pub.choice.nextqa.direct.grid.log_loss") == "1.321"
    assert book.cell("pub.choice.nextqa.headD.grid.log_loss") == "--"
    assert "pub.choice.nextqa.headD.grid.log_loss" in book.missing


def test_signed_values_go_to_math_mode_and_percent_is_escaped():
    book = mt.Book([entry("bench.choice.headD.pool016.bias", -0.0213),
                    entry("bench.yesno.kllora.pool016.yes_rate", 1234 / 1914, n=1914, k=1234)])
    assert book.cell("bench.choice.headD.pool016.bias") == "$-0.021$"
    assert book.cell("bench.yesno.kllora.pool016.yes_rate") == "64.5\\%"


def test_bold_marks_the_lowest_log_loss_excluding_the_constant_and_keeps_ties():
    ids = {"const": "pub.s.d.const.grid.log_loss", "a": "pub.s.d.a.grid.log_loss", "b": "pub.s.d.b.grid.log_loss",
           "c": "pub.s.d.c.grid.log_loss"}
    book = mt.Book([entry(ids["const"], 0.1), entry(ids["a"], 0.7454), entry(ids["b"], 0.7451),
                    entry(ids["c"], 0.9)])
    bold = book.lowest([ids["a"], ids["b"], ids["c"]])
    assert bold == {ids["a"], ids["b"]}                   # 0.745 and 0.745 tie at display precision
    assert ids["const"] not in bold


def test_post_hoc_entries_get_a_dagger():
    book = mt.Book([entry("pub.s.d.const.grid.log_loss", 0.69, status="post hoc")])
    assert book.cell("pub.s.d.const.grid.log_loss", dagger=True).endswith("$^\\dagger$")


def test_table1_lists_each_dataset_and_the_part_total():
    # Table 1 must show which datasets a part mixes and the frozen total id (INTERFACE 2.1) beside them, so a reader
    # can check the tree's item counts (e.g. KL-LoRA Score 3,280 = LSVQ train + NExT-QA counts) against the table.
    book = mt.Book([entry("split.kllora.score.fit.lsvq_train.videos", 2000),
                    entry("split.kllora.score.fit.lsvq_train.items", 2000),
                    entry("split.kllora.score.fit.nextqa_counts_train.videos", 1115),
                    entry("split.kllora.score.fit.nextqa_counts_train.items", 1152),
                    entry("split.kllora.score.fit.videos", 3115), entry("split.kllora.score.fit.items", 3152)])
    lines = mt.t1_lines(book, "kllora", "score", "fit")
    assert lines == ["LSVQ train: 2,000 / 2,000", "NExT-QA counts train: 1,115 / 1,152", "total: 3,115 / 3,152"]
    assert book.missing == []


def test_table1_empty_by_design_says_none_but_a_lost_part_is_reported():
    # The full-train Score heads have no out-of-domain set (total 0 by design): "none", not a missing "--". A part
    # with no ids at all is a pipeline gap and must reach stderr through book.missing.
    book = mt.Book([entry("split.fulltrain.score.test_ood.videos", 0), entry("split.fulltrain.score.test_ood.items", 0)])
    assert mt.t1_lines(book, "fulltrain", "score", "test_ood") == ["none"]
    assert book.missing == []
    assert mt.t1_lines(book, "matched", "choice", "fit") == []
    assert "split.matched.choice.fit.items" in book.missing


def test_table1_refuses_a_dataset_token_it_cannot_name():
    # Without a display name the cell would silently drop that dataset's line.
    book = mt.Book([entry("split.kllora.score.fit.mystery_set.items", 5), entry("split.kllora.score.fit.items", 5)])
    assert mt.unknown_split_tokens(book) == ["mystery_set"]


def test_table1_cell_keeps_each_count_pair_whole_and_entries_apart():
    # Table 1 sits in fixed-width columns (nested one-line tabulars made it 306 pt wider than the page). A wrap must
    # never split "videos / items" (a reader would pair the wrong numbers) and each dataset must start its own line.
    cell = mt.stack(["LSVQ train: 2,000 / 2,000", "total: 3,115 / 3,152"])
    assert "2,000~/~2,000" in cell and "3,115~/~3,152" in cell
    assert cell.count("\\par") == 1 and "tabular" not in cell
    assert mt.stack([]) == "--"


def test_table1_benchmark_rows_count_the_clips_that_carry_each_structure():
    # Not every clip carries items of every structure (the Yes/No items come from 496 of the 500 clips). A missing
    # per-structure clip count must show as the missing-id dash and be reported, never fall back to the total.
    # (The verbose table now lives in the supplement as tabS_splits_full.tex; the rule is unchanged.)
    book = mt.Book([entry("bench.clips", 500), entry("bench.clips.yesno", 496), entry("bench.items.yesno", 1914),
                    entry("bench.items.choice", 1507)])
    tex, used = mt.table_splits_full(book, "now")
    assert "496~/~1,914" in tex and "500~/~1,914" not in tex
    assert "--~/~1,507" in tex and "bench.clips.choice" in used.missing


def test_splits_full_is_the_verbose_table_under_its_own_label():
    # Sec. 5 cites tab:splits, which now belongs to the compact main-paper table. If the supplement copy kept that
    # label, LaTeX would resolve the citation to whichever float came last; so it must carry its own label.
    book = mt.Book([entry("split.fulltrain.choice.fit.nextqa_train.items", 2999),
                    entry("split.fulltrain.choice.fit.items", 2999)])
    tex, _ = mt.table_splits_full(book, "now")
    assert tex.startswith("% tabS_splits_full.tex: generated by")
    assert "\\label{tab:splits_full}" in tex and "\\label{tab:splits}" not in tex
    assert "\\begin{table*}" in tex and "% [NEON EDIT CAPTION]" in tex


# ---------------------------------------------------------------------------------------------- compact Table 1

def test_compact_table1_is_one_column_and_keeps_the_label_sec5_cites():
    # It replaces the verbose table in the main paper: a 1-column float (sized by the column, never the text width)
    # that keeps tab:splits so the existing citation in Sec. 5 still resolves. The selection statistics stay in
    # Sec. 4.2 only, so no diversity symbol may appear here.
    tex, _ = mt.table1(mt.Book([]), "now")
    assert tex.startswith("% tab1_splits.tex: generated by")
    assert "\\begin{table}[t]" in tex and "table*" not in tex and "\\textwidth" not in tex
    assert "\\label{tab:splits}" in tex and "% [NEON EDIT CAPTION]" in tex
    for sym in ("D_1", "D\\_1", "VS_1", "VS\\_1", "Vendi"):
        assert sym not in tex


def test_compact_table1_carries_the_benchmark_item_counts():
    # The compact table is where a main-paper reader finds how many items each structure contributes to the
    # benchmark (every benchmark number in Sec. 5 is read against these counts); a lost count must be a reported
    # dash, never a blank or the total.
    book = mt.Book([entry("bench.clips", 500), entry("bench.clips.choice", 458), entry("bench.clips.yesno", 496),
                    entry("bench.items.choice", 1507), entry("bench.items.yesno", 1914), entry("bench.items.score", 839),
                    entry("bench.items.all", 4260), entry("bench.pairs.yesno", 957), entry("bench.items.local", 1717),
                    entry("bench.items.global", 2543)])
    tex, used = mt.table1(book, "now")
    rows = {ln.split(" & ")[0].strip(): ln for ln in tex.splitlines() if " & " in ln and not ln.startswith("%")}
    assert "1,507 & 1,914 & 839 & 4,260" in rows["\\quad Items"]
    assert "458 & 496 & -- & 500" in rows["\\quad Clips"]
    assert "bench.clips.score" in used.missing
    assert "957" in tex and "1,717" in tex and "2,543" in tex


def test_compact_table1_gives_split_totals_with_the_dataset_names():
    # Each structure names its in-domain and out-of-domain test sets (read from the split ids of both regimes, so a
    # set that is in-domain for one regime and out-of-domain for the other appears on both sides), and each regime
    # row gives the part totals. The frozen Score heads have no out-of-domain test of their own (total 0): their
    # out-of-domain number is the held-out refit, marked as such.
    book = mt.Book([entry("split.fulltrain.score.fit.items", 4348),
                    entry("split.fulltrain.score.test_id.lsvq_test.items", 1000),
                    entry("split.fulltrain.score.test_id.nextqa_counts_test.items", 303),
                    entry("split.fulltrain.score.test_id.pt_counts_test.items", 1818),
                    entry("split.fulltrain.score.test_id.items", 3121), entry("split.fulltrain.score.test_ood.items", 0),
                    entry("split.fulltrain.score.holdout.pt_counts_test.items", 1818),
                    entry("split.fulltrain.score.holdout.items", 1818),
                    entry("split.kllora.score.test_ood.pt_counts_test.items", 1818),
                    entry("split.kllora.score.test_ood.items", 1818)])
    tex, used = mt.table1(book, "now")
    head = [ln for ln in tex.splitlines() if "\\textit{Score}" in ln][0]
    assert "LSVQ, NExT-QA counts, PT counts (ID); PT counts (OOD)" in head
    i = tex.splitlines().index(head)
    frozen, kllora = tex.splitlines()[i + 1], tex.splitlines()[i + 2]
    assert frozen.startswith("\\quad Frozen heads & 4,348 & -- & 3,121 & 1,818$^\\ddagger$")
    assert kllora.startswith("\\quad KL-LoRA & -- & -- & -- & 1,818 ")
    assert "split.fulltrain.score.rescale.items" in used.missing


# ---------------------------------------------------------------------------------------------- selection guide

GUIDE_VARS = ("direct", "temp1", "headA", "headD", "kllora")


def entry_ci(id_, value, ci, status="measured"):
    e = entry(id_, value, status=status)
    e = bvn.annotate(dict({k: v for k, v in e.items() if k not in ("display", "display_class", "display_ci", "match")},
                          ci95=list(ci), ci_unit="video"))
    return e


def guide_entries(s, ll, const, domain="ood", d="nextqa"):
    """ll: {variant: log loss}; the candidate and constant ids the guide reads for one cell."""
    if domain == "ood":
        ids, cid = {v: "bench.%s.%s.pool016.log_loss" % (s, v) for v in ll}, "bench.%s.const.pool016.log_loss" % s
    else:
        ids = {v: "pub.%s.%s.%s.grid.log_loss" % (s, d, v) for v in ll}
        cid = "pub.%s.%s.const.grid.log_loss" % (s, d)
    return [entry(ids[v], x) for v, x in ll.items()] + [entry(cid, const, status="post hoc")]


def test_guide_never_names_a_method_above_the_constant_guess_as_a_winner():
    # A reader takes the guide's cell as "use this". On the 500-clip Score set every method is worse than the oracle
    # constant guess, so naming the least bad one as a winner would recommend a method that loses to guessing.
    book = mt.Book(guide_entries("score", {"direct": 1.834, "temp1": 1.435, "headA": 1.605, "headD": 2.194,
                                           "kllora": 2.253}, 1.2651))
    cell = mt.guide_cell(book, "score", None, "ood")
    assert cell.startswith("none beats the constant guess (1.265")
    assert cell.endswith("least bad: 1-Temp (1.435)")
    # equal at display precision is not "below"
    book = mt.Book(guide_entries("yesno", dict(zip(GUIDE_VARS, (0.9, 0.6934, 0.8, 0.8, 0.8))), 0.6929))
    assert mt.guide_cell(book, "yesno", None, "ood").startswith("none beats the constant guess")
    # a method below the constant is named, alone
    book = mt.Book(guide_entries("yesno", dict(zip(GUIDE_VARS, (0.892, 0.672, 0.703, 0.681, 0.682))), 0.693))
    assert mt.guide_cell(book, "yesno", None, "ood") == "1-Temp (0.672)"


def test_guide_lists_every_tie_at_display_precision():
    # The 500-clip Choice result is a three-way tie: picking one would invent a winner the data do not have.
    book = mt.Book(guide_entries("choice", dict(zip(GUIDE_VARS, (1.605, 1.104, 1.0461, 1.0458, 1.0462))), 1.386))
    assert mt.guide_cell(book, "choice", None, "ood") == "View-Head, State-Head, KL-LoRA (tied, 1.046)"


def test_guide_adds_variants_whose_paired_ci_against_the_best_includes_zero():
    # A gap smaller than its paired interval is not a ranking. The rule is triggered only by a stored paired CI between
    # the best and the runner-up; then every variant whose paired CI against the best includes 0 is listed too.
    base = guide_entries("choice", dict(zip(GUIDE_VARS, (1.321, 0.808, 0.745, 0.746, 0.700))), 1.607,
                         domain="id")
    diff_temp1 = entry_ci("pub.choice.nextqa.diff_temp1_kllora.grid.log_loss", 0.108, (-0.01, 0.2))
    book = mt.Book(base + [diff_temp1])
    assert mt.guide_cell(book, "choice", "nextqa", "id") == "KL-LoRA (0.700)"      # no best-vs-runner-up CI stored
    book = mt.Book(base + [diff_temp1,
                           entry_ci("pub.choice.nextqa.diff_kllora_headA.grid.log_loss", -0.045, (-0.09, 0.002)),
                           entry_ci("pub.choice.nextqa.diff_headD_kllora.grid.log_loss", 0.046, (0.01, 0.08))])
    cell = mt.guide_cell(book, "choice", "nextqa", "id")
    assert cell == "KL-LoRA (0.700); paired CI includes 0: 1-Temp (0.808), View-Head (0.745)"
    assert "State-Head" not in cell
    assert "pub.choice.nextqa.diff_kllora_headA.grid.log_loss" in book.used


def test_guide_cell_with_a_missing_number_is_a_dash_not_a_partial_winner():
    # Choosing among the remaining candidates would silently drop the method whose number was lost.
    book = mt.Book(guide_entries("yesno", dict(zip(GUIDE_VARS[:4], (0.690, 0.523, 0.474, 0.417))), 0.693,
                                 domain="id"))
    assert mt.guide_cell(book, "yesno", "nextqa", "id") == "--"
    assert "pub.yesno.nextqa.kllora.grid.log_loss" in book.missing
    book = mt.Book(guide_entries("yesno", dict(zip(GUIDE_VARS, (0.690, 0.523, 0.474, 0.417, 0.402))), 0.693,
                                 domain="id")[:-1])
    assert mt.guide_cell(book, "yesno", "nextqa", "id") == "--"
    assert "pub.yesno.nextqa.const.grid.log_loss" in book.missing


def test_guide_table_shape_and_rule_comment():
    tex, used = mt.table4_guide(mt.Book([]), "now")
    assert tex.startswith("% tab4_guide.tex: generated by")
    assert "\\begin{table}[t]" in tex and "table*" not in tex and "\\label{tab:guide}" in tex
    pre = tex.split("\\begin{table}")[0]
    assert "% Rule:" in pre                                # the rule sits in a comment above the table
    body = [ln.split(" & ")[0] for ln in tex.splitlines() if " & " in ln and not ln.startswith("%")]
    assert body[1:] == ["Choice", "Yes/No", "Score/Count"]
    assert "pub.score.nextqa_counts.kllora.grid.log_loss" in used.missing


# ---------------------------------------------------------------------------------------------- Score addendum

def addendum_rows(tex):
    """{(group, set): [cells]} of the generated body rows (daggers stripped from the labels)."""
    out, group = {}, None
    for ln in tex.splitlines():
        if ln.startswith("%") or not ln.endswith("\\\\") or " & " not in ln:
            continue
        cells = [c.strip() for c in ln[:-2].split(" & ")]
        if not cells[1]:
            continue                                       # header rows
        if cells[0]:
            group = cells[0].replace(mt.DAGGER, "")
        out[(group, cells[1].replace(mt.DAGGER, ""))] = cells[2:]
    return out


SA = {c: i for i, c in enumerate(("direct", "temp1", "pvtemp", "mtemp1", "headA", "headD", "perlevel_const",
                                  "perlevel_state", "const"))}
MATCHED_SPLIT = [entry("split.matched.score.test_id.lsvq_test.items", 1000, status="config"),
                 entry("split.matched.score.test_id.nextqa_counts_test.items", 303, status="config"),
                 entry("split.matched.score.test_ood.pt_counts_test.items", 1818, status="config")]


def test_score_addendum_says_not_estimable_leaves_unrun_cells_blank_and_dashes_lost_ones():
    # Three different absences must look different: a head that cannot be estimated (no training label at one level)
    # is "n/e"; a variant that was never run on that row is blank; a number the pipeline lost is "--" and reported.
    book = mt.Book(MATCHED_SPLIT + [
        entry("pub.score.pt_counts_lodo.perlevel_const.grid.log_loss", "not estimable", status="post hoc"),
        entry("pub.score.lsvq.headA.grid.log_loss", 2.146)])
    tex, used = mt.table_score_addendum(book, "now")
    rows = addendum_rows(tex)
    assert rows[("Held out", "PT counts")][SA["perlevel_const"]].startswith("n/e")
    assert rows[("Held out", "LSVQ")][SA["mtemp1"]] == ""
    assert rows[("In-domain", "LSVQ")][SA["pvtemp"]] == ""
    assert "pub.score.lsvq_lodo.mtemp1.grid.log_loss" not in used.used + used.missing
    assert "2.146" in rows[("In-domain", "LSVQ")][SA["headA"]]
    assert rows[("In-domain", "LSVQ")][SA["headD"]] == "--"
    assert "pub.score.lsvq.headD.grid.log_loss" in used.missing


def test_score_addendum_places_matched_1temp_by_the_role_of_its_own_split():
    # The matched categorical 1-Temp is fitted on KL-LoRA's split, which never sees PT counts: its PT counts number is
    # a held-out result and must not sit in an in-domain row. The role is read from the matched split ids.
    book = mt.Book(MATCHED_SPLIT + [entry("pub.score.pt_counts.mtemp1.grid.log_loss", 1.596, n=18180),
                                    entry("pub.score.lsvq.mtemp1.grid.log_loss", 1.495, n=10000)])
    rows = addendum_rows(mt.table_score_addendum(book, "now")[0])
    assert rows[("In-domain", "PT counts")][SA["mtemp1"]] == ""
    assert "1.596" in rows[("Held out", "PT counts")][SA["mtemp1"]]
    assert "1.495" in rows[("In-domain", "LSVQ")][SA["mtemp1"]]
    # without a split id saying which side it is on, the cell is a reported gap, not a guess
    book = mt.Book([entry("pub.score.pt_counts.mtemp1.grid.log_loss", 1.596, n=18180)])
    tex, used = mt.table_score_addendum(book, "now")
    assert addendum_rows(tex)[("In-domain", "PT counts")][SA["mtemp1"]] == "--"
    assert "split.matched.score.test_id.pt_counts_test.items" in used.missing


def test_score_addendum_held_out_constant_reuses_the_in_domain_value_only_on_the_same_rows():
    # The held-out refit changes the heads, not the test rows, so the oracle constant of a held-out set is its
    # in-domain value; that is reused only when the direct readout (no fit involved) has the same value and n on
    # both rows, otherwise the cell is a reported gap.
    book = mt.Book([entry("pub.score.lsvq.const.grid.log_loss", 1.0071, status="post hoc", n=10000),
                    entry("pub.score.lsvq.direct.grid.log_loss", 1.8391, n=10000),
                    entry("pub.score.lsvq_lodo.direct.grid.log_loss", 1.8391, status="post hoc", n=10000),
                    entry("pub.score.nextqa_counts.const.grid.log_loss", 1.324, status="post hoc", n=3030),
                    entry("pub.score.nextqa_counts.direct.grid.log_loss", 1.459, n=3030),
                    entry("pub.score.nextqa_counts_lodo.direct.grid.log_loss", 1.512, status="post hoc", n=3030),
                    entry("pub.score.pt_counts_lodo.const.grid.log_loss", 1.408, status="post hoc", n=18180)])
    tex, used = mt.table_score_addendum(book, "now")
    rows = addendum_rows(tex)
    assert rows[("Held out", "LSVQ")][SA["const"]].startswith("1.007")
    assert rows[("Held out", "NExT-QA counts")][SA["const"]] == "--"
    assert "pub.score.nextqa_counts_lodo.const.grid.log_loss" in used.missing
    assert rows[("Held out", "PT counts")][SA["const"]].startswith("1.408")


def test_score_addendum_bold_skips_the_constant_and_benchmark_rows_use_the_stored_variants():
    # The constant guess is an oracle reference, not a method, so it is never bold even when it is lowest. The
    # 500-clip rows show only the variants the benchmark stored: its per-level head is the constant one.
    book = mt.Book([entry("pub.score.lsvq.const.grid.log_loss", 1.007, status="post hoc"),
                    entry("pub.score.lsvq.headD.grid.log_loss", 1.124),
                    entry("pub.score.lsvq.headA.grid.log_loss", 2.146),
                    entry("bench.score.perlevel.pool016.log_loss", 1.948),
                    entry("bench.score.temp1.pool016.log_loss", 1.435),
                    entry("bench.score.const.pool016.log_loss", 1.265, status="post hoc")])
    tex, _ = mt.table_score_addendum(book, "now")
    rows = addendum_rows(tex)
    assert "\\textbf" not in rows[("In-domain", "LSVQ")][SA["const"]]
    assert "\\textbf{1.124}" in rows[("In-domain", "LSVQ")][SA["headD"]]
    pooled = [k for k in rows if k[1].startswith("pooled")][0]
    assert "1.948" in rows[pooled][SA["perlevel_const"]] and "\\textbf{1.435}" in rows[pooled][SA["temp1"]]
    for c in ("pvtemp", "mtemp1", "perlevel_state"):
        assert rows[pooled][SA[c]] == ""
    assert "\\label{tab:score_addendum}" in tex and "% [NEON EDIT CAPTION]" in tex


def test_table3_marks_30f_cells_of_heads_that_read_the_frame_count():
    # A head that reads frames/16 sees 1.875 at 30f, beyond every trained rung, so its 30f numbers are extrapolations
    # and must say so; its pooled 0f-16f numbers are not. The flag comes from an id: a lost flag is reported as
    # missing, never silently read as "no".
    book = mt.Book([entry("config.heads.reads_n_frames.yesno.headA", "yes", status="config"),
                    entry("config.heads.reads_n_frames.yesno.headD", "no", status="config"),
                    entry("bench.yesno.headA.f30.log_loss", 0.6949), entry("bench.yesno.headD.f30.log_loss", 0.6591),
                    entry("bench.yesno.headA.pool016.log_loss", 0.7031)])
    tex, used = mt.table3(book, "now")
    rows = {ln.split(" & ")[0]: ln for ln in reversed(tex.splitlines()) if " & " in ln}   # first group wins
    assert "0.695$^\\ast$" in rows["View-Head"]
    assert "0.703$^\\ast$" not in rows["View-Head"] and "$^\\ast$" not in rows["State-Head"]
    assert "config.heads.reads_n_frames.yesno.kllora" in used.missing


def test_table3_group_header_gives_items_and_clips():
    # The intervals resample clips, so a reader needs each structure's clip count beside its item count.
    book = mt.Book([entry("bench.items.yesno", 1914), entry("bench.clips.yesno", 496)])
    tex, _ = mt.table3(book, "now")
    assert "Yes/No (1,914 items, 496 clips)" in tex


def test_tables_compile_shape(tmp_path):
    book = mt.Book([entry("pub.choice.nextqa.direct.grid.log_loss", 1.321112)])
    tex, used = mt.table2(book, "now")
    assert "pub.choice.nextqa.headD.grid.log_loss" in used.missing
    assert tex.count("\\begin{table*}") == 1 and tex.count("\\end{table*}") == 1
    assert "\\label{tab:public}" in tex and "% [NEON EDIT CAPTION]" in tex
    assert "multirow" not in tex and "siunitx" not in tex
    # every row has the same number of cells as the column spec
    body = [ln for ln in tex.splitlines() if ln.endswith("\\\\") and not ln.startswith("%")]
    widths = {ln.count("&") for ln in body if "multicolumn" not in ln}
    assert len(widths) == 1


def test_lint_flags_banned_aliases_in_comments_and_escaped_forms(tmp_path):
    sec = tmp_path / "sec"
    sec.mkdir()
    (sec / "a.tex").write_text("Clean line.\n% a comment naming D\\_s3 and Route 2\n")
    (sec / "4_2_selection.tex").write_text("The Vendi score.\n")
    (sec / "b.tex").write_text("This ensures nothing. The Vendi score again.\n")
    hits, warns = ct.scan_tex(str(tmp_path))
    found = {(os.path.basename(f), line, s) for f, line, s in hits}
    assert ("a.tex", 2, "D\\_s3") in found and ("a.tex", 2, "Route 2") in found
    wfiles = {(os.path.basename(f), s) for f, _, s in warns}
    assert ("b.tex", "ensures") in wfiles and ("b.tex", "Vendi") in wfiles
    assert ("4_2_selection.tex", "Vendi") not in wfiles


def test_lint_exit_codes(tmp_path):
    (tmp_path / "ok.tex").write_text("Head D and 1-Temp only.\n")
    vn = tmp_path / "VERIFIED_NUMBERS.json"
    vn.write_text(json.dumps({"entries": [{"id": "pub.x.y", "paper_term": "Head D"}]}))
    assert ct.main(["--tex-root", str(tmp_path), "--numbers", str(vn)]) == 0
    vn.write_text(json.dumps({"entries": [{"id": "pub.x.y", "paper_term": "the Noul head"}]}))
    assert ct.main(["--tex-root", str(tmp_path), "--numbers", str(vn)]) == 1


# ---------------------------------------------------------------------------------------------- Table 4 caption clause

YN_IDS = {"id_kllora": "pub.yesno.nextqa.kllora.grid.log_loss", "id_headD": "pub.yesno.nextqa.headD.grid.log_loss",
          "ood_temp1": "bench.yesno.temp1.pool016.log_loss", "ood_headD": "bench.yesno.headD.pool016.log_loss",
          "ood_kllora": "bench.yesno.kllora.pool016.log_loss"}


def test_guide_caption_clause_takes_its_numbers_from_vn_and_yields_to_a_stored_paired_ci():
    # The Yes/No winners differ from the runners-up by 0.01-0.015 with no paired interval stored, so the caption must
    # say they are point-estimate orderings, with the numbers of VERIFIED_NUMBERS (sentinels here, so a hard-coded
    # 0.402 would fail). Once a paired CI is stored for a compared pair, the wording must change by itself.
    vals = {"id_kllora": 0.4019, "id_headD": 0.4171, "ood_temp1": 0.6723, "ood_headD": 0.6811, "ood_kllora": 0.6824}
    base = [entry(YN_IDS[k], v) for k, v in vals.items()]
    clause = mt.yesno_clause(mt.Book(base))
    assert "ordered by point estimate, as no paired CIs are stored" in clause
    assert ("in-domain KL-LoRA 0.402 vs.\\ State-Head 0.417; out-of-domain 1-Temp 0.672 vs.\\ State-Head 0.681 and "
            "KL-LoRA 0.682") in clause
    clause = mt.yesno_clause(mt.Book([entry(YN_IDS[k], v + 0.1) for k, v in vals.items()]))
    assert "KL-LoRA 0.502 vs.\\ State-Head 0.517" in clause
    paired = entry_ci("pub.yesno.nextqa.diff_kllora_headD.grid.log_loss", -0.0152, (-0.031, 0.001))
    clause = mt.yesno_clause(mt.Book(base + [paired]))
    assert "no paired CIs are stored" not in clause and "KL-LoRA vs.\\ State-Head $-0.015$" in clause
    tex, used = mt.table4_guide(mt.Book(base), "now")
    cap = [ln for ln in tex.splitlines() if ln.startswith("\\caption{")][0]
    assert "ordered by point estimate" in cap and "% [NEON EDIT CAPTION]" in tex


# ---------------------------------------------------------------------------------------------- pre-registration

def prereg_entries(errata_bg=None):
    ids = {}
    for run, kind, h, ts in (("frozen", "spec", "bd0fa065cbb9", "2026-11-28 21:03:50"),
                             ("frozen", "expectations", "26924d846294", "2026-11-28 22:04:38"),
                             ("kllora", "spec", "a33707ce3eb6", "2026-11-30 17:08:49"),
                             ("kllora", "expectations", "a979ef218bd9", "2026-11-30 17:10:35"),
                             ("kllora", "errata", "07e0b0987d88", "2026-11-30 18:01:09")):
        first = "2026-11-28 22:27:18" if run == "frozen" else "2026-11-30 18:24:08"
        ids["config.prereg.%s.%s.sha256" % (run, kind)] = h + "0" * 52
        ids["config.prereg.%s.%s.before_gpu" % (run, kind)] = (
            "yes: dated %s -0600 by its modification time; first GPU job %s -0600" % (ts, first))
    ids["config.prereg.frozen.first_gpu"] = "2026-11-28 22:27:18 -0600"
    ids["config.prereg.kllora.first_gpu"] = "2026-11-30 18:24:08 -0600"
    for kind, h, ts in (("expectations", "4ea661a629b9", "2026-11-30 16:41:07"),
                        ("errata", "5456d22624fc", "2026-11-30 17:22:55")):
        ids["config.prereg.addendum.%s.sha256" % kind] = h + "1" * 52
        ids["config.prereg.addendum.%s.before_gpu" % kind] = (
            "not applicable (CPU only); dated %s -0600 by its modification time; earliest run log written later" % ts)
    ids["config.prereg.frozen.errata.sha256"] = "98b60c66b465" + "2" * 52
    ids["config.prereg.frozen.errata.before_gpu"] = errata_bg or (
        "no: the file changed after its earliest hash record; current file last modified 2026-11-29 08:13:21 -0600; "
        "errata E8 and E9 are dated 2026-11-29 (E9 00:50: the Score 'Answer: ' prefill, from a GPU gate run, before "
        "the Score readout run)")
    ids["config.prereg.frozen.errata.records"] = ("some/manifest.json errata_sha256 (2026-11-28 22:04:49 -0600): "
                                                  "DIFFERENT hash 3641274821dc")
    return [entry(i, v, status="config") for i, v in ids.items()]


def prereg_rows(tex):
    return {ln.split(" & ")[0]: ln.split(" & ")[1:] for ln in tex.splitlines()
            if " & " in ln and not ln.startswith("%") and not ln.startswith("Artifact")}


def test_prereg_table_takes_hashes_times_and_first_gpu_from_the_prereg_ids():
    # Every cell is read from config.prereg.* (a reader checks the hashes against the files): prefixes are the first
    # 12 hex of the stored hash, times come from the stored strings, and a Yes carries the run's first GPU time.
    tex, used = mt.table_prereg(mt.Book(prereg_entries()), "now")
    rows = prereg_rows(tex)
    assert rows["Frozen spec"][:3] == ["\\texttt{bd0fa065cbb9}", "11-28 21:03", "Yes (22:27) \\\\"]
    assert rows["KL-LoRA errata"][2] == "Yes (18:24) \\\\"
    assert rows["Score add.\\ exp."][1:] == ["11-30 16:41", "CPU only \\\\"]
    assert used.missing == []
    assert "11-28 22:04 holds a different hash (\\texttt{3641274821dc})" in tex
    assert "E9 (00:50) before the Score readout run" in tex
    assert "\\label{tab:prereg}" in tex and "% [NEON EDIT CAPTION]" in tex and "\\begin{table}[t]" in tex
    # a first-GPU time that disagrees with the before-GPU string is a reported gap, not a silent pick
    es = [e for e in prereg_entries() if e["id"] != "config.prereg.kllora.first_gpu"]
    es.append(entry("config.prereg.kllora.first_gpu", "2026-11-30 18:30:00 -0600", status="config"))
    tex, used = mt.table_prereg(mt.Book(es), "now")
    assert prereg_rows(tex)["KL-LoRA spec"][2] == "-- \\\\" and "config.prereg.kllora.first_gpu" in used.missing


def test_frozen_errata_cell_is_never_yes():
    # The frozen errata file changed after its earliest hash record (E8, E9 added on 11-29). Printing "Yes" there would
    # claim a pre-registration the record does not support; an unreadable string must be a reported dash, never Yes.
    tex, _ = mt.table_prereg(mt.Book(prereg_entries()), "now")
    cell = prereg_rows(tex)["Frozen errata"]
    assert cell[1:] == ["11-29 08:13", "No (E8, E9) \\\\"] and "Yes" not in cell[2]
    assert "errata E8 and E9 were added on 11-29" in tex
    tex, used = mt.table_prereg(mt.Book(prereg_entries("unclear: changed at some point")), "now")
    cell = prereg_rows(tex)["Frozen errata"]
    assert cell[2] == "-- \\\\" and "config.prereg.frozen.errata.before_gpu" in used.missing


# ---------------------------------------------------------------------------------------------- diversity audit

def audit_entries(rnd_vs1=164.9711):
    es = [entry("bench.clips", 500), entry("sel.random_ext.n_sets", 100), entry("sel.round2.base_clips", 194)]
    sel = {"vs_q05": 339.646, "vs_q1": 219.145, "vs_q2": 86.754, "vs_qinf": 12.985, "paircos_mean": 0.0731,
           "nncos_mean": 0.3501, "nncos_p90": 0.4271, "d1_mean": 5.4841}
    rnd = {"vs_q05": (303.172, 1.166), "vs_q1": (rnd_vs1, 1.772), "vs_q2": (45.792, 1.269), "vs_qinf": (8.055, 0.164),
           "paircos_mean": (0.110, 0.002), "nncos_mean": (0.418, 0.003), "nncos_p90": (0.541, 0.009),
           "d1_mean": (5.555, 0.030)}
    top = {"vs_q05": 251.619, "vs_q1": 99.745, "vs_q2": 18.601, "vs_qinf": 4.623, "paircos_mean": 0.204,
           "nncos_mean": 0.509, "nncos_p90": 0.605, "d1_mean": 8.028}
    for k in sel:
        es += [entry("sel.audit.selected.%s" % k, sel[k], status="post hoc"),
               entry("sel.audit.random.%s.mean" % k, rnd[k][0], status="post hoc"),
               entry("sel.audit.random.%s.sd" % k, rnd[k][1], status="post hoc"),
               entry("sel.audit.topd1.%s" % k, top[k], status="post hoc")]
    return es


def test_diversity_audit_reads_vn_and_bolds_the_best_by_value():
    # Bold must follow the numbers, not the column: highest VS and lowest cosine. The intra-clip row has no direction
    # and is never bold. The header's 100 and the caption's 194 come from their ids.
    tex, used = mt.table_diversity_audit(mt.Book(audit_entries()), "now")
    rows = {ln.split(" & ")[0]: ln for ln in tex.splitlines() if " & " in ln and not ln.startswith("%")}
    assert "\\textbf{219.145} & $164.971 \\pm 1.772$ & 99.745" in rows["Global $\\mathrm{VS}_{1}$"]
    assert "\\textbf{0.073} & $0.110 \\pm 0.002$ & 0.204" in rows["Pairwise cosine (mean $\\downarrow$)"]
    assert "\\textbf" not in rows["Intra-clip $D_1$ (mean)"] and "5.484 & $5.555 \\pm 0.030$ & 8.028" in tex
    assert "Selected $500$ & Random ext.\\ (100) & Top-$500$ $D_1$" in tex
    assert "$100$ random feasible extensions of the $194$-clip base" in tex and used.missing == []
    assert "\\setlength{\\tabcolsep}{3.5pt}" in tex and "\\begin{tabular}{@{}lrrr@{}}" in tex
    # Wider than one column (264.9 pt natural width against the 237.1 pt column of the CVPR kit), so it is a
    # full-width float; content and font size stay as drafted.
    assert tex.count("\\begin{table*}[t]") == 1 and tex.count("\\end{table*}") == 1 and "\\begin{table}" not in tex
    assert "\\label{tab:diversity_audit}" in tex and "\\footnotesize" in tex
    tex, _ = mt.table_diversity_audit(mt.Book(audit_entries(rnd_vs1=250.0)), "now")
    row = [ln for ln in tex.splitlines() if ln.startswith("Global $\\mathrm{VS}_{1}$")][0]
    assert "$\\mathbf{250.000 \\pm 1.772}$" in row and "\\textbf{219.145}" not in row


# ---------------------------------------------------------------------------------------------- compute budget

def compute_entries():
    es = []
    leak = "film15_eval/logs/f15a0_66303.out on g001, vcdm_q job 65101 (compute008)"
    for st, parts in (("selection", ("search", "extract")), ("frozen", ("decode", "readout", "fit")),
                      ("kllora", ("gate", "train", "eval")), ("bench", ("decode", "bundle", "gate", "readout", "score"))):
        for pt in parts + ("all",):
            gpu = 1 if pt in ("readout", "gate", "train", "eval") and st != "selection" else 0
            es += [entry("compute.%s.%s.jobs" % (st, pt), 3), entry("compute.%s.%s.wall_hours" % (st, pt), 1.23456),
                   entry("compute.%s.%s.gpu_hours" % (st, pt), 2.5 if gpu else 0)]
            if pt != "all":
                es.append(entry("compute.%s.%s.gpus_per_job" % (st, pt), gpu))
    es += [entry("compute.frozen.shared.launches", 43), entry("compute.frozen.shared.wall_hours", 7.4114),
           entry("compute.frozen.shared.capped_launches", 41), entry("compute.total.all.jobs", 47),
           entry("compute.total.all.wall_hours", 25.6427), entry("compute.total.all.gpu_hours", 33.0583),
           entry("compute.gpu.model", "NVIDIA H100 PCIe"), entry("compute.gpu.per_job", 1)]
    for k in ("bench_items", "bench_clips", "bench_metadata", "kllora_adapter", "frozen_fit_choice",
              "frozen_fit_yesno", "frozen_fit_score"):
        es.append(entry("artifact.%s.sha256" % k, "0123456789ab" + "f" * 52))
    for e in es:                               # sources and notes name folders, jobs and nodes: none may leak
        e["source"], e["note"] = leak, leak
    return es


def test_compute_table_reads_vn_and_names_no_folder_job_node_or_banned_string():
    # The table is printed in the paper: numbers only from VERIFIED_NUMBERS, and no internal folder, code, job or node
    # name (the sources and notes of the entries name all of them), no banned alias, no path.
    tex, used = mt.table_compute(mt.Book(compute_entries()), "now")
    assert used.missing == []
    assert "Total & & 47 & 25.643 & 33.058" in tex and "& GPU & 43$^\\ast$ & 7.411 & n/a" in tex
    assert "\\quad Training & GPU & 3 & 1.235 & 2.500" in tex and "\\quad Clip search & CPU & 3 & 1.235 & 0" in tex
    assert "\\texttt{0123456789ab}" in tex and "f" * 13 not in tex
    assert "1 GPU (NVIDIA H100 PCIe)" in tex and "41 of 43" in tex
    assert vc.banned_in(tex) == [] and vc.banned_in(tex, case_sensitive=False) == []
    # the printed lines (the generated-by comment names the generator and VERIFIED_NUMBERS, as in every table)
    body = "\n".join(ln for ln in tex.splitlines() if not ln.startswith("%"))
    for bad in ("film15", "vcdm", "f15", "g001", "compute008", "65101", "66303", ".out", ".py", ".json", "logs/"):
        assert bad not in body.lower(), bad
    assert set(re.findall(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", body)) <= {"Yes/No", "n/a"}
    # Readers do not know the internal "gate" term: both pre-run checks (KL-LoRA, benchmark evaluation) are named so.
    assert body.count("\\quad Pre-run check & GPU & 3 & 1.235 & 2.500") == 2 and not re.search(r"\bgate\b", body, re.I)
    assert "\\label{tab:compute}" in tex and "\\columnwidth" in tex and "table*" not in tex
