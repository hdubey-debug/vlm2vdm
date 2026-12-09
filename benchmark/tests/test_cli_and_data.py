"""The data files, the Python API and the command line end to end.

Why: every command trusts a few facts about the data (each item's clip exists, answers lie in the answer space,
noul pairs are one true and one false claim, clips have items); check_dataset() is what guarantees them, so it must
catch each kind of break. The bundled data must match its metadata (counts and sha256), so that a report names
exactly the data it was computed on, and it must say plainly that it is a draft.
"""
import collections
import copy
import hashlib
import json
import os

import pytest

import film15
from film15.data import DATA_DIR, check_dataset, load_clips, load_items, load_metadata

from helpers import FIXTURE_DATA, RELEASE_ROOT, run_cli, tiny, write_data, write_jsonl


@pytest.mark.parametrize("data_dir", [DATA_DIR, FIXTURE_DATA], ids=["bundled", "fixture"])
def test_data_is_consistent_and_matches_its_metadata(data_dir):
    clips, items, meta = load_clips(data_dir), load_items(data_dir), load_metadata(data_dir)
    assert check_dataset(clips, items) == []
    assert len(clips) >= 1 and len(items) >= 1
    assert meta["name"] == film15.NAME
    assert meta["version"] == "0.1.0-draft" and meta["validated"] is False
    assert (meta["n_clips"], meta["n_items"]) == (len(clips), len(items))
    for name in ("clips.jsonl", "items.jsonl"):
        with open(os.path.join(data_dir, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == meta["files"][name]["sha256"]
    assert meta["counts"]["primitive"] == {p: sum(1 for it in items if it["primitive"] == p)
                                           for p in ("noul", "choice", "score")}
    assert meta["counts"]["brief_version"] == dict(collections.Counter(it["brief_version"] for it in items))
    assert not any(s.startswith("/") or ":\\" in s for s in _strings(meta))     # no paths of the build machine


def test_every_bundled_item_names_a_brief_published_in_docs():
    # A reader must be able to read the exact brief an item was written under: docs/annotation_brief_<version>.md.
    versions = {it["brief_version"] for it in load_items(DATA_DIR)}
    assert versions and versions <= {"v3", "v4", "v5b"}, versions
    for v in versions:
        assert os.path.isfile(os.path.join(RELEASE_ROOT, "docs", "annotation_brief_%s.md" % v)), v


def _strings(obj):
    if isinstance(obj, dict):
        obj = list(obj.keys()) + list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            for s in _strings(v):
                yield s
    elif isinstance(obj, str):
        yield obj


def test_fixture_is_the_five_pilot_clips():
    items = load_items(FIXTURE_DATA)
    assert [c["clip_id"] for c in load_clips(FIXTURE_DATA)] == ["p01", "p02", "p03", "p04", "p05"]
    assert len(items) == 38
    assert collections.Counter(it["primitive"] for it in items) == {"noul": 18, "choice": 12, "score": 8}
    # the pilot was written under a pilot brief that is not published, so its items say so instead of v3 or v4
    assert {it["brief_version"] for it in items} == {"pilot-v2"}


def _broken(change):
    clips, items = tiny()
    clips, items = copy.deepcopy(clips), copy.deepcopy(items)
    change(clips, items)
    return check_dataset(clips, items)


@pytest.mark.parametrize("change, fragment", [
    (lambda c, i: i[0].update(primitive="truefalse"), "primitive 'truefalse'"),
    (lambda c, i: i[1].update(answer="yes"), "pair k1-P1: needs exactly two claims"),
    (lambda c, i: i[4].update(answer="E"), "answer 'E' is not a letter"),
    (lambda c, i: i[6].update(answer="2"), "answer '2' is not an integer 0-4"),
    (lambda c, i: i[6]["options"].pop("4"), "options must map 0, 1, 2, 3, 4"),
    (lambda c, i: i[5].update(clip_id="k9"), "clip 'k9' is not in the clips"),
    (lambda c, i: i[5].update(start_s=31), "start_s is 31 but the clip has 30"),
    (lambda c, i: i[5].update(item_id="k1-C01"), "item_id missing or repeated"),
    (lambda c, i: i[5].update(extra=1), "fields must be exactly"),
    (lambda c, i: i[2].update(brief_version=" "), "brief_version is empty"),
    (lambda c, i: c[0].update(end_s=40), "end_s = start_s + 15"),
    (lambda c, i: c.append(dict(c[0], clip_id="k2", youtube_id="yt_k2", url=film15.data.youtube_url("yt_k2", 30))),
     "clip k2 has no items"),
])
def test_check_dataset_catches_each_break(change, fragment):
    errs = _broken(change)
    assert any(fragment in e for e in errs), errs


def test_python_api_defaults_to_the_bundled_data():
    items = film15.load_items()
    assert film15.load_clips() == load_clips(DATA_DIR)
    report = film15.evaluate([{"item_id": items[0]["item_id"], "answer": items[0]["answer"]}])
    assert report["dataset"]["name"] == film15.NAME and report["dataset"]["validated"] is False
    assert report["accuracy"]["overall"]["correct"] == 1 and report["n_items"] == len(items)


def test_cli_info(tmp_path):
    code, out, _ = run_cli("info", "--data-dir", FIXTURE_DATA)
    assert code == 0, out
    assert "0.1.0-draft  DRAFT: annotations not yet validated" in out
    assert "clips 5 | items 38 | noul pairs 9" in out
    assert "primitive  noul 18 | choice 12 | score 8" in out
    assert "noul: yes 9, no 9 | choice: A 3, B 3, C 3, D 3 | score: 0 3, 1 2, 2 3, 3 0, 4 0" in out
    code, out, _ = run_cli("--version")
    assert code == 0 and out.strip() == "%s %s" % (film15.NAME, film15.__version__)
    code, _, err = run_cli()
    assert code == 2 and "command" in err
    code, _, err = run_cli("info", "--data-dir", str(tmp_path))
    assert code == 2 and "data file not found" in err


def test_cli_evaluate_table_and_json(tmp_path):
    clips, items = tiny()
    data = write_data(str(tmp_path / "data"), clips, items)
    preds = write_jsonl(str(tmp_path / "p.jsonl"), [{"item_id": it["item_id"], "answer": it["answer"]}
                                                     for it in items[:4]])
    out = str(tmp_path / "report.json")
    code, stdout, _ = run_cli("evaluate", preds, "--out", out, "--data-dir", data)
    assert code == 0, stdout
    assert "predictions for 4 of 8 items (coverage 0.500)" in stdout
    assert "primitive = noul" in stdout and "Probabilities: none given" in stdout
    with open(out) as f:
        report = json.load(f)
    with open(preds) as f:
        assert report == film15.evaluate([json.loads(x) for x in f], data_dir=data)   # same numbers as the API
    assert report["accuracy"]["overall"]["accuracy"] == 0.5 and report["noul_pairs"]["accuracy"] == 1.0
    assert report["dataset"]["version"] == "0-test"
    bad = write_jsonl(str(tmp_path / "bad.jsonl"), [{"item_id": "k1-N01", "answer": "y"}])
    code, stdout, _ = run_cli("evaluate", bad, "--data-dir", data)
    assert code == 1 and "INVALID" in stdout


def test_examples_baselines_run(tmp_path):
    import subprocess
    import sys
    from helpers import RELEASE_ROOT
    p = subprocess.run([sys.executable, os.path.join(RELEASE_ROOT, "examples", "baselines.py"), "--data-dir",
                        FIXTURE_DATA, "--out-dir", str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 0, p.stderr
    assert "random baseline" in p.stdout and "majority baseline" in p.stdout
    code, out, _ = run_cli("evaluate", str(tmp_path / "majority.jsonl"), "--data-dir", FIXTURE_DATA)
    assert code == 0
    # the majority answer of the fixture: noul tie yes/no -> "yes"; choice tie -> "A"; score 0 and 2 tie -> 0
    with open(str(tmp_path / "majority.jsonl")) as f:
        preds = [json.loads(x) for x in f]
    by_prim = {it["item_id"]: it["primitive"] for it in load_items(FIXTURE_DATA)}
    assert {by_prim[p["item_id"]]: p["answer"] for p in preds} == {"noul": "yes", "choice": "A", "score": 0}
