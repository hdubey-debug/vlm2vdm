"""The standard prompts written by `export`.

Why: results are comparable across models only if every model gets the same text for the same item, so the
templates are fixed here to the character. The export is what a model sees, so it must never carry the answer or
anything that points to it (evidence times, how the wrong options were made, the annotator's notes).
"""
import json

from film15.data import load_items
from film15.prompts import EXPORT_FIELDS, build_prompt, export_rows

from helpers import FIXTURE_DATA, run_cli, tiny

ITEMS = {it["item_id"]: it for it in tiny()[1]}


def test_noul_template():
    assert build_prompt(ITEMS["k1-N01"]) == "Claim: text of k1-N01\nIs this claim true? Answer yes or no."


def test_choice_template():
    assert build_prompt(ITEMS["k1-C01"]) == ("text of k1-C01\nA. first option\nB. second option\nC. third option\n"
                                             "D. fourth option\nAnswer with the letter.")


def test_score_template():
    assert build_prompt(ITEMS["k1-S01"]) == ("text of k1-S01\n0 = never\n1 = once\n2 = twice\n3 = three times\n"
                                             "4 = four or more times\nAnswer with a single number from 0 to 4.")


def test_rows_have_frames_and_answer_space_and_no_gold():
    rows = {r["item_id"]: r for r in export_rows(tiny()[1])}
    for r in rows.values():
        assert tuple(r) == EXPORT_FIELDS
        assert len(r["frames"]) == 30 and len(set(r["frames"])) == 30
        assert r["frames"][0] == "frame_00.0s.jpg" and r["frames"][15] == "frame_07.5s.jpg"
        assert r["frames"][-1] == "frame_14.5s.jpg"
        for k in ("answer", "evidence_span", "key_times", "falsification", "annotator_comments", "pair_id"):
            assert k not in r
    assert rows["k1-N01"]["answer_space"] == ["yes", "no"]
    assert rows["k1-C01"]["answer_space"] == ["A", "B", "C", "D"]
    assert rows["k1-S01"]["answer_space"] == [0, 1, 2, 3, 4]
    assert (rows["k1-S01"]["start_s"], rows["k1-S01"]["end_s"], rows["k1-S01"]["youtube_id"]) == (30, 45, "yt_k1")


def test_cli_export_writes_one_row_per_item(tmp_path):
    out = str(tmp_path / "prompts.jsonl")
    code, _, err = run_cli("export", "--out", out, "--data-dir", FIXTURE_DATA)
    assert code == 0 and "wrote 38 prompts" in err
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    items = load_items(FIXTURE_DATA)
    assert [r["item_id"] for r in rows] == [it["item_id"] for it in items]
    gold_texts = {it["annotator_comments"] for it in items if it["annotator_comments"]}
    for r, it in zip(rows, items):
        assert r["prompt"] == build_prompt(it)
        assert it["prompt_text"] in r["prompt"]
        assert not any(t in json.dumps(r) for t in gold_texts)
