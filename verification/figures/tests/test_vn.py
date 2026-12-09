"""Tests of vdmfig.vn, the only door between a figure script and a number.

Why these matter: every number printed in a figure must be a verified number. A missing id must stop the figure
(a silent fallback would print a stale or invented value), an unsourced entry has no number to print, and the
inputs log must name every id and figdata file a figure used, with the hash of the VERIFIED_NUMBERS file it read,
because that file is regenerated while the figures are being built. Design facts of the method text that have no
id are the one allowed exception, and they must show up in the same log with their source.
"""
import hashlib
import json
import os
import sys

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vdmfig import vn  # noqa: E402


def write_vn(path, entries, generated="2026-12-08 12:00:00 CST"):
    with open(path, "w") as f:
        json.dump({"meta": {"generated": generated, "n_entries": len(entries)}, "entries": entries}, f)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def entry(id_, value, display):
    return {"id": id_, "value": value, "display": display, "status": "config", "paper_term": "t " + id_}


@pytest.fixture
def book(tmp_path, monkeypatch):
    vn_path = str(tmp_path / "VERIFIED_NUMBERS.json")
    sha = write_vn(vn_path, [entry("config.lora.rank", 16, "16"), entry("config.heads.pca_dims", 64, "64"),
                             entry("bench.score.x.unsourced", None, "")])
    figdata = tmp_path / "figdata"
    figdata.mkdir()
    monkeypatch.setattr(vn, "VN_PATH", vn_path)
    monkeypatch.setattr(vn, "FIGDATA_DIR", str(figdata))
    monkeypatch.setattr(vn, "LOG_DIR", str(tmp_path / "logs"))
    vn.reset()
    yield {"sha": sha, "figdata": figdata, "logs": tmp_path / "logs"}
    vn.reset()


def test_get_returns_value_and_display_and_raises_on_a_missing_id(book):
    e = vn.get("config.lora.rank")
    assert e["value"] == 16 and e["display"] == "16"
    assert vn.display("config.heads.pca_dims") == "64"
    assert vn.value("config.heads.pca_dims") == 64
    with pytest.raises(KeyError):
        vn.get("config.lora.rank_typo")


def test_an_unsourced_entry_has_no_number_to_print(book):
    with pytest.raises(ValueError):
        vn.get("bench.score.x.unsourced")


def test_log_lists_every_used_id_and_figdata_file_with_hashes_and_nothing_unused(book):
    vn.get("config.lora.rank")
    vn.get("config.lora.rank")                               # a repeat is listed once
    (book["figdata"] / "curve.json").write_text(json.dumps({"x": [1, 2]}))
    assert vn.figdata("curve.json") == {"x": [1, 2]}
    with pytest.raises(FileNotFoundError):                   # raised at access, not at import
        vn.figdata("not_written_yet.npz")
    with pytest.raises(ValueError):                          # no escaping the figdata folder
        vn.figdata("../VERIFIED_NUMBERS.json")
    assert vn.design("views.full.dense.frames", 16, "sec/3_method.tex Sec. 3.2") == 16
    path = vn.write_log("figX_test")
    text = open(path).read()
    assert path == str(book["logs"] / "figX_test_inputs.txt")
    assert "config.lora.rank" in text and "config.heads.pca_dims" not in text
    assert text.count("config.lora.rank") == 1
    assert book["sha"] in text and "2026-12-08 12:00:00 CST" in text
    sha_curve = hashlib.sha256((book["figdata"] / "curve.json").read_bytes()).hexdigest()
    assert "curve.json" in text and sha_curve in text
    assert "views.full.dense.frames" in text and "sec/3_method.tex Sec. 3.2" in text


def test_one_run_reads_one_version_and_logs_that_version(book):
    # The file is regenerated while figures are built: a figure must not mix two versions, and its log must name
    # the version it actually read, not whatever is on disk when the log is written.
    vn.get("config.lora.rank")
    new_sha = write_vn(vn.VN_PATH, [entry("config.lora.rank", 99, "99")], generated="2026-12-08 13:00:00 CST")
    assert new_sha != book["sha"]
    assert vn.value("config.lora.rank") == 16
    text = open(vn.write_log("figX_test")).read()
    assert book["sha"] in text and new_sha not in text


def test_project_source_files_are_logged_with_their_hash_and_must_live_in_the_project(book, tmp_path, monkeypatch):
    # Some figures read a data file the spec names directly (the frame cache the model saw, the released items, the
    # stored per-row predictions). Those reads must be as traceable as a VN id: path and sha256 in the log.
    root = tmp_path / "project"
    (root / "film" / "frames").mkdir(parents=True)
    f = root / "film" / "frames" / "c001.json"
    f.write_text(json.dumps({"t_rel_s": [0.0, 1.0]}))
    monkeypatch.setattr(vn, "PROJECT_ROOT", str(root))
    assert vn.source("film/frames/c001.json", "frame times of the 16-frame cache") == str(f)
    with pytest.raises(FileNotFoundError):
        vn.source("film/frames/c999.json", "missing")
    with pytest.raises(ValueError):                          # nothing outside the project folder
        vn.source("../outside.json", "escape")
    text = open(vn.write_log("figX_test")).read()
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    assert "film/frames/c001.json" in text and sha in text and "frame times of the 16-frame cache" in text


def test_a_figdata_label_keeps_the_file_name_out_of_the_log(book):
    # Some figdata file names carry source-video ids, which may never be printed anywhere: the log then shows a
    # label and the sha256 (which still identifies the file) instead of the name.
    name = "fig3_rejected_SRCID123_s6_00.jpg"
    (book["figdata"] / name).write_bytes(b"\xff\xd8 not really a jpeg")
    assert vn.figdata(name, label="fig3 rejected frame 00") == str(book["figdata"] / name)
    text = open(vn.write_log("figX_test")).read()
    assert "SRCID123" not in text and "fig3 rejected frame 00" in text
    assert hashlib.sha256((book["figdata"] / name).read_bytes()).hexdigest() in text


def test_ci95_is_given_exactly_where_the_entry_displays_a_ci_and_the_id_is_logged(book):
    # The figure specs draw a 95 % CI "wherever the VN entry has display_ci": an entry whose CI the verification
    # did not display has no whisker to draw, and a whisker drawn from an undisplayed CI would be unverifiable.
    e_ci = dict(entry("pub.x.d_acc", 0.109, "+0.109"), ci95=[0.0449, 0.1731], display_ci="[+0.045, +0.173]")
    e_hidden = dict(entry("pub.x.rho", 0.299, "0.299"), ci95=[0.1, 0.4], display_ci="")
    e_none = entry("config.lora.rank", 16, "16")
    write_vn(vn.VN_PATH, [e_ci, e_hidden, e_none])
    vn.reset()
    assert vn.ci95("pub.x.d_acc") == (0.0449, 0.1731)
    assert vn.ci95("pub.x.rho") is None
    assert vn.ci95("config.lora.rank") is None
    with pytest.raises(KeyError):
        vn.ci95("pub.x.missing")
    text = open(vn.write_log("figX_test")).read()
    assert "pub.x.d_acc" in text and "pub.x.rho" in text
