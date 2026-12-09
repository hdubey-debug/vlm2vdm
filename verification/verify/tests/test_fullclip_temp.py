"""Unit tests of fullclip_temp.py (check C2) on synthetic rows; no stored run is read.

  PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m pytest -p no:cacheprovider -q paper/verify/tests

Why these matter: C2 claims that ONLY the rows change between the reference 1-Temp and the full-view 1-Temp. So the
fit with the view filter off must be the reference fit itself (heads_typed's own call), the filter must read nothing
but 16-frame full-view rows, and with several datasets it must give the stored per-view temperature of that view
(the script's anchor against results_typed.json). Entries that carry a banned code alias would fail the paper lint.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import fullclip_temp as fc  # noqa: E402

ht = fc.ht


def synth(form, n_items=160, datasets=None, seed=0):
    """Rows of one decision type: every item under the 10 grid views (view weights of SPEC §3); one item in four is
    a val item, the rest train; two items per video. The 16-frame full view is sharper than the others."""
    rng = np.random.default_rng(seed)
    views = list(ht.GRID_VIEWS)
    sharp = {v: (3.0 if v == "full_d" else 1.0) for v in views}
    frames = {"full_d": 16, "full_m": 8, "full_s": 4, "left_d": 8, "left_m": 4, "left_s": 2, "right_d": 8,
              "right_m": 4, "right_s": 2, "none": 0}
    lab, z, s, view, split, vid, ds, w, nf = [], [], [], [], [], [], [], [], []
    for i in range(n_items):
        dataset = "a" if datasets is None else datasets(i)
        y = int(rng.integers(4 if form == "choice" else 2))
        for v in views:
            if form == "choice":
                lg = rng.normal(size=4)
                lg[y] += 1.0
                lg = sharp[v] * lg
                z.append(lg - np.logaddexp.reduce(lg))
            else:
                s.append([sharp[v] * (rng.normal() + (2 * y - 1) * 0.8)])
            lab.append(y)
            view.append(v)
            split.append("val" if i % 4 == 0 else "train")
            vid.append("v%d" % (i // 2))
            ds.append(dataset)
            w.append(ht.VIEW_WEIGHTS[v])
            nf.append(frames[v])
    d = {"form": form, "type": "choice" if form == "choice" else "noul", "label": np.array(lab),
         "weight": np.array(w), "dataset": np.array(ds), "split": np.array(split), "view": np.array(view),
         "video_id": np.array(vid), "n_frames": np.array(nf)}
    if form == "choice":
        d["z"] = np.array(z)
        d["valid"] = np.ones(d["z"].shape, dtype=bool)
    else:
        d["s"] = np.array(s)
        d["valid"] = np.ones(d["s"].shape, dtype=bool)
    return d


@pytest.mark.parametrize("form", ["choice", "ordered"])
def test_filter_off_is_the_reference_fit(form):
    d = synth(form)
    head, info = fc.fit_temperature(d, "train")
    tr = d["split"] == "train"
    sub = ht.subset(d, tr)
    ref, _ = ht.fit_head(form, "T", sub, ht.row_weights(sub["weight"], sub["dataset"]), lam=0.0)
    assert head["T"] == ref["T"]
    assert info["n_rows"] == int(tr.sum()) and info["views"] == sorted(ht.GRID_VIEWS)


def test_full_view_fit_reads_only_full_view_rows():
    d = synth("ordered")
    head, info = fc.fit_temperature(d, "train", "full_d")
    assert info["views"] == ["full_d"]
    other = d["view"] != "full_d"
    d_other = dict(d, s=np.where(other[:, None], 5.0 * d["s"], d["s"]))
    assert fc.fit_temperature(d_other, "train", "full_d")[0]["T"] == head["T"]
    d_full = dict(d, s=np.where(other[:, None], d["s"], 2.0 * d["s"]))
    assert abs(fc.fit_temperature(d_full, "train", "full_d")[0]["T"] - head["T"]) > 1e-3


def test_full_view_fit_equals_per_view_temperature_with_unequal_datasets():
    d = synth("ordered", n_items=200, datasets=lambda i: "a" if i < 110 else ("b" if i < 170 else "c"))
    tr = d["split"] == "train"
    sub = ht.subset(d, tr)
    per_view = ht.fit_view_temperatures("ordered", sub, ht.row_weights(sub["weight"], sub["dataset"]))
    assert fc.fit_temperature(d, "train", "full_d")[0]["T"] == pytest.approx(per_view["full_d"]["T"], rel=1e-10)


def test_temperature_probs_follow_the_temperature():
    d = synth("choice", n_items=20)
    head, _ = fc.fit_temperature(d, "train")
    p_raw, p_t = fc.temp_probs(head, d)
    tau = head["params"]["tau"]
    e = np.exp(tau * d["z"])
    assert np.allclose(p_raw, np.exp(d["z"]), atol=1e-12)
    assert np.allclose(p_t, e / e.sum(axis=1, keepdims=True), atol=1e-12)


def _entry(**kw):
    a = dict(id_="pub.yesno.nextqa.fulltemp1.f0.log_loss", value=0.7, n=1200, k=None, ci=None, ci_unit=None,
             paper_term="1-Temp fitted on 16-frame full views only, Yes/No, NExT-QA test, 0f, log loss",
             source="vcdm_typed/runs/mass_nu_20261129", source_keys="cand_logp; view full_d", recipe="mean",
             status="post hoc")
    a.update(kw)
    return fc.make_entry(**a)


def test_entries_refuse_banned_aliases_and_bad_fields():
    e = _entry()
    assert e["section"] == "§5.4" and e["script"] == "paper/verify/fullclip_temp.py"
    for bad in ("pub.noul.nextqa.fulltemp1.f0.log_loss", "pub.yesno.nextqa.full_d.f0.log_loss",
                "Pub.yesno.nextqa.fulltemp1.f0.log_loss", "pub.yesno.nextqa.t_global.f0.log_loss"):
        with pytest.raises(ValueError):
            _entry(id_=bad)
    with pytest.raises(ValueError):
        _entry(paper_term="1-Temp fitted on full_d rows")
    with pytest.raises(ValueError):
        _entry(ci=[0.1, 0.2])                      # an interval needs its unit
    with pytest.raises(ValueError):
        _entry(value=float("nan"))
    with pytest.raises(ValueError):
        _entry(status="guess")
