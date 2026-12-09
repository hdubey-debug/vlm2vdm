"""Tests of the merger's display and match rules (INTERFACE.md section 5) and its refusals.

Why these matter: the merger is the single source of truth for every number in the paper. A wrong rounding rule
silently prints a number the artifacts do not support (753/1200 is exactly 0.6275; binary floats round it to 0.627,
the class demo printed 62.8 %), a dropped entry hides a changed tree number, and a duplicate id lets two coders
disagree without anyone noticing.
"""
import json
import os
import sys

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_verified_numbers as bvn  # noqa: E402


def mk(id_, value, tree=None, n=None, k=None, section="§5.2", term=None, status="measured", ci=None, unit=None,
       unsourced=False):
    e = {"id": id_, "value": value, "n": n, "k": k, "ci95": ci, "ci_unit": unit,
         "paper_term": term or ("term for " + id_), "source": "x.json", "source_keys": "a.b", "script": "t.py",
         "recipe": "r", "status": status, "section": section, "tree_value": tree, "note": ""}
    if unsourced:
        e["match"] = "unsourced"
    return e


def test_exact_tie_rounds_half_up_from_the_fraction_not_the_float():
    # 753/1200 = 0.6275 exactly; float rounding gives 0.627, the paper must print 0.628 / 62.8 %
    e = mk("pub.yesno.nextqa.direct.f0.accuracy", 753 / 1200, tree="0.627", n=1200, k=753)
    out = bvn.annotate(e)
    assert out["display"] == "0.628"
    assert out["match"] == "changed"
    e2 = mk("pub.x.share", 753 / 1200, tree="62.8 %", n=1200, k=753)
    assert bvn.annotate(e2)["match"] == "match"
    assert bvn.annotate(e2)["display"] == "62.8 % (753/1,200)"


def test_percent_tree_value_is_compared_as_a_percent():
    e = mk("pub.yesno.videocon.direct.grid.reject_rate", 3741 / 6000, tree="62%", n=6000, k=3741)
    out = bvn.annotate(e)
    assert out["match"] == "match"
    assert out["display"] == "62.4 % (3,741/6,000)"
    e = mk("pub.yesno.videocon.kllora.grid.reject_rate", 2231 / 6000, tree="38%", n=6000, k=2231)
    assert bvn.annotate(e)["match"] == "changed"


def test_signed_differences_keep_the_sign_and_the_tree_precision():
    e = mk("pub.choice.nextqa.diff_kllora_mtemp1.f0.log_loss", -0.10405, tree="-0.104")
    out = bvn.annotate(e)
    assert (out["display"], out["match"]) == ("-0.104", "match")
    e = mk("pub.choice.nextqa.diff_headD_headA.grid.log_loss", 0.000920454, tree="+0.0009")
    out = bvn.annotate(e)
    assert out["match"] == "match"
    assert out["display"] == "+0.0009"           # the tree printed 4 decimals: never show less than the tree
    e = mk("bench.choice.headD.pool016.bias", 0.01234)
    assert bvn.annotate(e)["display"] == "+0.012"


def test_counts_temperatures_metrics_and_strings():
    assert bvn.annotate(mk("bench.items.choice", 2949, tree="2,949"))["display"] == "2,949"
    assert bvn.annotate(mk("bench.items.choice", 2949, tree="2,949"))["match"] == "match"
    assert bvn.annotate(mk("bench.items.choice", 2950, tree="2,949"))["match"] == "changed"
    t = bvn.annotate(mk("fit.choice.headD.rescale.T", 1.453237, tree="~ 1.45"))
    assert (t["display"], t["match"]) == ("1.45", "match")
    t = bvn.annotate(mk("fit.choice.headA.rescale.T", 1.483543, tree="~ 1.45"))
    assert (t["display"], t["match"]) == ("1.48", "changed")
    m = bvn.annotate(mk("pub.choice.nextqa.temp1.grid.log_loss", 0.8082130918, tree="0.808"))
    assert (m["display"], m["match"]) == ("0.808", "match")
    s = bvn.annotate(mk("pub.yesno.nextqa.kllora.hitmiss4.q1_status", "not evaluable", tree="not evaluable"))
    assert (s["display"], s["match"]) == ("not evaluable", "match")
    assert bvn.annotate(mk("pub.x.status", "pass", tree="not evaluable"))["match"] == "changed"


def test_new_unsourced_and_unparseable_tree_values():
    assert bvn.annotate(mk("pub.x.y", 0.5))["match"] == "new"
    u = bvn.annotate(mk("pub.x.z", None, tree="0.83", unsourced=True))
    assert (u["match"], u["display"]) == ("unsourced", "")
    assert bvn.annotate(mk("pub.x.w", 0.83, tree="0.83 -> 0.98"))["match"] == "manual"


def test_half_up_applies_to_negative_ties_away_from_zero():
    assert bvn.round_half_up(bvn.exact_value(mk("a.b", -0.0275)), 3) == bvn.Decimal("-0.028")


def _write(tmp_path, name, entries):
    p = tmp_path / name
    p.write_text(json.dumps(entries))
    return str(p)


def test_duplicate_ids_across_files_are_refused(tmp_path):
    a = _write(tmp_path, "a_numbers.json", [mk("pub.x.y", 0.5)])
    b = _write(tmp_path, "b_numbers.json", [mk("pub.x.y", 0.6)])
    with pytest.raises(bvn.MergeError) as exc:
        bvn.merge([a, b])
    assert "pub.x.y" in str(exc.value)


def test_banned_alias_in_a_paper_term_is_refused(tmp_path):
    a = _write(tmp_path, "a_numbers.json", [mk("pub.x.y", 0.5, term="D_s3 on the full_d view")])
    with pytest.raises(bvn.MergeError) as exc:
        bvn.merge([a])
    assert "D_s3" in str(exc.value)


def test_every_entry_reaches_the_markdown_and_changes_are_listed_first(tmp_path):
    a = _write(tmp_path, "a_numbers.json", [
        mk("pub.choice.nextqa.temp1.grid.log_loss", 0.8082, tree="0.808"),
        mk("pub.yesno.nextqa.direct.f0.accuracy", 753 / 1200, tree="0.627", n=1200, k=753, section="§1.6"),
        mk("odd.section.entry", 1.5, section="Appendix Z"),
        mk("pub.x.unsourced", None, tree="0.5", unsourced=True, section="§5.2")])
    entries, inputs = bvn.merge([a])
    md = bvn.render_md(entries, inputs, missing=["bench_numbers.json"], command="cmd")
    changed = md.index("## Changed vs. the locked tree")
    unsourced = md.index("## Unsourced")
    first_section = md.index("## §1.6")
    assert changed < unsourced < first_section
    assert "pub.yesno.nextqa.direct.f0.accuracy" in md[changed:unsourced]
    assert "pub.x.unsourced" in md[unsourced:first_section]
    assert "odd.section.entry" in md[md.index("## Other"):]
    for e in entries:
        assert e["id"] in md
    assert "bench_numbers.json" in md
