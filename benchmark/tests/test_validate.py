"""Checking predictions before scoring them.

Why: a prediction that is silently coerced or dropped changes the score without anyone noticing. "Yes" instead of
"yes", the string "2" instead of the number 2, probabilities that do not sum to 1 or name an answer the item does not
have: each must be reported, with the line it is on, and must stop the evaluation.
"""
import math
import os

import pytest

from film15.metrics import validate_predictions

from helpers import FIXTURE_DATA, run_cli, tiny, write_jsonl

ITEMS = tiny()[1]


def errors(preds):
    return validate_predictions(preds, ITEMS)


def test_valid_predictions_have_no_errors():
    assert errors([{"item_id": "k1-N01", "answer": "no"},
                   {"item_id": "k1-C01", "answer": "D", "probs": {"D": 1.0}},          # left-out answers are 0
                   {"item_id": "k1-S01", "answer": 0, "probs": {"0": 0.5, "4": 0.5}},
                   {"item_id": "k1-S02", "answer": 4, "probs": None, "model_output": "four"}]) == []


@pytest.mark.parametrize("pred, fragment", [
    ({"item_id": "k1-N99", "answer": "yes"}, "not an item of the benchmark"),
    ({"answer": "yes"}, "not an item of the benchmark"),
    ({"item_id": "k1-N01"}, "answer is missing"),
    ({"item_id": "k1-N01", "answer": "Yes"}, 'answer "Yes" is not valid for a noul item'),
    ({"item_id": "k1-N01", "answer": True}, "answer True is not valid"),
    ({"item_id": "k1-C01", "answer": "E"}, 'answer "E" is not valid for a choice item'),
    ({"item_id": "k1-C01", "answer": "b"}, 'answer "b" is not valid'),
    ({"item_id": "k1-S01", "answer": "2"}, 'answer "2" is not valid for a score item'),
    ({"item_id": "k1-S01", "answer": 2.0}, "answer 2.0 is not valid"),
    ({"item_id": "k1-S01", "answer": True}, "answer True is not valid"),
    ({"item_id": "k1-S01", "answer": 5}, "answer 5 is not valid"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": [0.5, 0.5]}, "probs must be an object"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": {"yes": 0.5, "maybe": 0.5}}, "'maybe' is not an answer"),
    ({"item_id": "k1-S01", "answer": 2, "probs": {2: 1.0}}, "is not an answer of this item"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": {"yes": 1.2, "no": -0.2}}, "is not a probability"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": {"yes": float("nan"), "no": 0.5}}, "is not a probability"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": {"yes": True}}, "is not a probability"),
    ({"item_id": "k1-N01", "answer": "yes", "probs": {"yes": "0.5", "no": 0.5}}, "is not a probability"),
    ({"item_id": "k1-C01", "answer": "B", "probs": {"A": 0.3, "B": 0.6}}, "probs sum to 0.9, not 1"),
])
def test_each_kind_of_bad_prediction_is_reported(pred, fragment):
    errs = errors([pred])
    assert len(errs) == 1, errs
    assert fragment in errs[0], errs[0]
    assert errs[0].startswith("prediction 1")


def test_probability_sum_tolerance_is_1e6():
    near = {"item_id": "k1-N01", "answer": "yes", "probs": {"yes": 0.6 + 5e-7, "no": 0.4}}
    far = {"item_id": "k1-N02", "answer": "yes", "probs": {"yes": 0.6 + 2e-6, "no": 0.4}}
    assert errors([near]) == []
    assert len(errors([far])) == 1
    assert not math.isclose(sum(far["probs"].values()), 1.0, abs_tol=1e-6)


def test_duplicate_item_is_an_error():
    errs = errors([{"item_id": "k1-N01", "answer": "yes"}, {"item_id": "k1-N01", "answer": "no"}])
    assert errs == ["prediction 2: item_id k1-N01 is predicted more than once"]


def test_cli_validate_reports_line_numbers_and_exit_codes(tmp_path):
    good = write_jsonl(str(tmp_path / "good.jsonl"), [{"item_id": "p03-N01", "answer": "yes"}, "",
                                                      {"item_id": "p03-S02", "answer": 0}])
    code, out, _ = run_cli("validate", good, "--data-dir", FIXTURE_DATA)
    assert code == 0 and out.startswith("OK: 2 predictions for 38 items"), out
    bad = write_jsonl(str(tmp_path / "bad.jsonl"), [{"item_id": "p03-N01", "answer": "yes"}, "",
                                                    {"item_id": "p03-S02", "answer": "0"}, "{not json"])
    code, out, _ = run_cli("validate", bad, "--data-dir", FIXTURE_DATA)
    assert code == 1
    assert "INVALID: 2 problem(s)" in out
    assert "line 4: not valid JSON" in out
    assert 'line 3 (p03-S02): answer "0" is not valid for a score item' in out
    code, _, err = run_cli("validate", os.path.join(str(tmp_path), "missing.jsonl"), "--data-dir", FIXTURE_DATA)
    assert code == 2 and "error:" in err
