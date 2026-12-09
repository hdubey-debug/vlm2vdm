"""Metrics on cases worked out by hand (README, "Metrics").

Why: a benchmark is only as good as its scoring. A missing prediction that silently drops out of the denominator,
a Brier score in the one-sided form instead of the sum, an ECE bin edge on the other side, or a top label taken from
the stated answer instead of the probabilities would each change every reported number. The expected values below
are literals derived by hand, not recomputed with the package's formulas.
"""
import pytest

from film15 import InvalidPredictions, evaluate
from film15.data import answer_space

from helpers import tiny

approx = pytest.approx


def run(preds):
    return evaluate(preds, items=tiny()[1])


def test_perfect_predictions_score_one_and_zero_loss():
    items = tiny()[1]
    preds = [{"item_id": it["item_id"], "answer": it["answer"],
              "probs": {str(a): 1.0 if a == it["answer"] else 0.0 for a in answer_space(it)}} for it in items]
    r = run(preds)
    assert r["coverage"] == 1.0
    assert r["accuracy"]["overall"] == {"n": 8, "answered": 8, "correct": 8, "accuracy": 1.0, "coverage": 1.0}
    for field in ("primitive", "scope", "operator"):
        assert all(g["accuracy"] == 1.0 for g in r["accuracy"][field].values())
    assert r["noul_pairs"] == {"n": 2, "correct": 2, "accuracy": 1.0}
    assert r["score"] == {"n": 2, "answered": 2, "exact_accuracy": 1.0, "within_one_accuracy": 1.0, "mae": 0.0}
    p = r["probabilities"]
    assert p["overall"]["n"] == 8
    assert p["overall"]["log_loss"] == approx(0.0, abs=1e-12)
    assert p["overall"]["brier"] == approx(0.0, abs=1e-12)
    assert p["overall"]["ece"] == approx(0.0, abs=1e-12)
    assert p["primitive"]["score"]["rps"] == approx(0.0, abs=1e-12)


# The hand-worked case: N03 and N04 have no prediction; S02 has an answer but no probs.
#   item    truth  answer  probs                       -ln p(truth)        Brier (sum)                top, conf, right
#   N01     yes    yes     yes .8  no .2               -ln .8 = 0.22314355  .2^2 + .2^2 = 0.08          yes .8  right
#   N02     no     yes     yes .6  no .4               -ln .4 = 0.91629073  .6^2 + .6^2 = 0.72          yes .6  wrong
#   C01     B      B       A .1 B .7 C .1 D .1         -ln .7 = 0.35667494  .01+.09+.01+.01 = 0.12      B   .7  right
#   C02     D      A       A .5 D .5 (B, C left out)   -ln .5 = 0.69314718  .25 + .25 = 0.5             A   .5  wrong (tie -> A)
#   S01     2      3       "2" .5 "3" .5               -ln .5 = 0.69314718  .25 + .25 = 0.5             2   .5  right (tie -> 2)
#   S02     0      0       -
HAND = [{"item_id": "k1-N01", "answer": "yes", "probs": {"yes": 0.8, "no": 0.2}},
        {"item_id": "k1-N02", "answer": "yes", "probs": {"yes": 0.6, "no": 0.4}},
        {"item_id": "k1-C01", "answer": "B", "probs": {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}},
        {"item_id": "k1-C02", "answer": "A", "probs": {"A": 0.5, "D": 0.5}},
        {"item_id": "k1-S01", "answer": 3, "probs": {"2": 0.5, "3": 0.5}},
        {"item_id": "k1-S02", "answer": 0}]


def test_accuracy_counts_missing_predictions_as_wrong():
    r = run(HAND)
    # right: N01, C01, S02 -> 3 of 8 items (N03, N04 missing count as wrong); 6 of 8 answered
    assert r["accuracy"]["overall"] == {"n": 8, "answered": 6, "correct": 3, "accuracy": 0.375, "coverage": 0.75}
    assert r["n_predicted"] == 6 and r["coverage"] == 0.75
    prim = r["accuracy"]["primitive"]
    assert (prim["noul"]["correct"], prim["noul"]["n"], prim["noul"]["accuracy"]) == (1, 4, 0.25)
    assert prim["choice"]["accuracy"] == 0.5 and prim["score"]["accuracy"] == 0.5
    scope = r["accuracy"]["scope"]
    assert scope["local"]["accuracy"] == approx(2 / 3.0)          # N01 right, N02 wrong, C01 right
    assert scope["global"]["accuracy"] == approx(0.2)              # only S02 right of N03 N04 C02 S01 S02
    op = r["accuracy"]["operator"]
    assert [op[k]["accuracy"] for k in ("order", "role", "transition", "causal", "count")] == [0.5, 1.0, 0.0, 0.0, 0.5]


def test_noul_pair_needs_both_claims_right():
    r = run(HAND)
    assert r["noul_pairs"] == {"n": 2, "correct": 0, "accuracy": 0.0}     # P1 half right, P2 missing
    r = run([{"item_id": "k1-N01", "answer": "yes"}, {"item_id": "k1-N02", "answer": "no"},
             {"item_id": "k1-N03", "answer": "yes"}, {"item_id": "k1-N04", "answer": "yes"}])
    assert r["accuracy"]["primitive"]["noul"]["accuracy"] == 0.75
    assert r["noul_pairs"] == {"n": 2, "correct": 1, "accuracy": 0.5}


def test_score_exact_within_one_and_mae():
    r = run(HAND)
    # S01: 3 vs 2 (off by one), S02: 0 vs 0 -> exact 1/2, within one 2/2, MAE (1 + 0) / 2
    assert r["score"] == {"n": 2, "answered": 2, "exact_accuracy": 0.5, "within_one_accuracy": 1.0, "mae": 0.5}
    r = run([{"item_id": "k1-S01", "answer": 4}])
    # S02 missing: wrong for exact and within-one, left out of the MAE (over answered items)
    assert r["score"] == {"n": 2, "answered": 1, "exact_accuracy": 0.0, "within_one_accuracy": 0.0, "mae": 2.0}


def test_probability_metrics_hand_values():
    p = run(HAND)["probabilities"]
    o = p["overall"]
    assert (o["n"], o["coverage"]) == (5, 0.625)
    # (0.22314355 + 0.91629073 + 0.35667494 + 0.69314718 + 0.69314718) / 5
    assert o["log_loss"] == approx(0.57648072, abs=1e-8)
    assert o["brier"] == approx(0.384)                       # (0.08 + 0.72 + 0.12 + 0.5 + 0.5) / 5
    # bins: .8 in (.7,.8] |1-.8|; .6 in (.5,.6] |0-.6|; .7 in (.6,.7] |1-.7|; two at .5 in (.4,.5]: acc .5 conf .5
    assert o["ece"] == approx(0.22)                          # (0.2 + 0.6 + 0.3 + 0) / 5
    assert "rps" not in o
    noul, choice, score = (p["primitive"][k] for k in ("noul", "choice", "score"))
    assert (noul["n"], noul["coverage"]) == (2, 0.5)
    assert noul["log_loss"] == approx(0.56971714, abs=1e-8)  # (0.22314355 + 0.91629073) / 2
    assert noul["brier"] == approx(0.4)                      # sum form: twice the one-sided (0.04 + 0.36) / 2
    assert noul["ece"] == approx(0.4)                        # (0.2 + 0.6) / 2
    assert (choice["n"], choice["coverage"]) == (2, 1.0)
    assert choice["log_loss"] == approx(0.52491106, abs=1e-8)
    assert choice["brier"] == approx(0.31)
    assert choice["ece"] == approx(0.4)                      # (0.3 + 0.5) / 2: the A/D tie goes to A, wrong
    assert (score["n"], score["coverage"]) == (1, 0.5)
    assert score["log_loss"] == approx(0.69314718, abs=1e-8)
    assert score["brier"] == approx(0.5)
    assert score["ece"] == approx(0.5)                       # the 2/3 tie goes to 2, right: |1 - 0.5|
    # cumulative over 0..3: predicted 0, 0, .5, 1; truth (2) 0, 0, 1, 1 -> (0 + 0 + .25 + 0) / 4
    assert score["rps"] == approx(0.0625)


def test_log_loss_floors_a_zero_probability():
    p = run([{"item_id": "k1-N01", "answer": "no", "probs": {"no": 1.0}}])["probabilities"]
    assert p["overall"]["log_loss"] == approx(34.538776394910684)   # -ln(1e-15) = 15 ln 10
    assert p["overall"]["brier"] == approx(2.0)                      # the worst case of the sum form


def test_rps_known_values():
    # truth 2, all mass on 0: cumulative 1, 1, 1, 1 vs 0, 0, 1, 1 -> (1 + 1 + 0 + 0) / 4
    r = run([{"item_id": "k1-S01", "answer": 0, "probs": {"0": 1.0}}])
    assert r["probabilities"]["primitive"]["score"]["rps"] == approx(0.5)
    # truth 0, uniform: cumulative .2, .4, .6, .8 vs 1, 1, 1, 1 -> (.64 + .36 + .16 + .04) / 4
    r = run([{"item_id": "k1-S02", "answer": 0, "probs": {str(k): 0.2 for k in range(5)}}])
    assert r["probabilities"]["primitive"]["score"]["rps"] == approx(0.3)


def test_ece_bins_are_closed_on_the_right():
    # .7 (right) falls in (.6, .7] and .75 (wrong) in (.7, .8]: two bins, (|1 - .7| + |0 - .75|) / 2 = 0.525.
    # With bins closed on the left both would share [.7, .8) and give |.5 - .725| = 0.225.
    r = run([{"item_id": "k1-C01", "answer": "B", "probs": {"A": 0.1, "B": 0.7, "C": 0.1, "D": 0.1}},
             {"item_id": "k1-C02", "answer": "A", "probs": {"A": 0.75, "D": 0.25}}])
    assert r["probabilities"]["primitive"]["choice"]["ece"] == approx(0.525)


def test_ece_top_label_comes_from_probs_not_from_the_answer():
    # answer "no" is wrong, but the most probable answer in probs ("yes", .9) is right: |1 - .9| = 0.1, not .9
    r = run([{"item_id": "k1-N01", "answer": "no", "probs": {"yes": 0.9, "no": 0.1}}])
    assert r["accuracy"]["overall"]["correct"] == 0
    assert r["probabilities"]["overall"]["ece"] == approx(0.1)


def test_no_predictions_at_all():
    r = run([])
    assert r["accuracy"]["overall"] == {"n": 8, "answered": 0, "correct": 0, "accuracy": 0.0, "coverage": 0.0}
    assert r["noul_pairs"]["accuracy"] == 0.0
    assert r["score"]["mae"] is None and r["score"]["within_one_accuracy"] == 0.0
    assert r["probabilities"] is None


def test_invalid_predictions_are_refused_not_scored():
    with pytest.raises(InvalidPredictions) as e:
        run([{"item_id": "k1-N01", "answer": "maybe"}, {"item_id": "nope", "answer": "yes"}])
    assert len(e.value.errors) == 2
    assert isinstance(e.value, ValueError)
