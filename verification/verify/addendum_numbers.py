"""Score addendum: per-level heads in-domain and leave-one-dataset-out (SPEC_PHASE1_VERIFY.md §5):
out/addendum_numbers.json, section "§6", post hoc (the addendum is post hoc: EXPECTATIONS_EXP1_ADDENDUM_20261130.md).

Source: exp1_wrapup_20261130/results/addendum_results.json (STEP1_RESULTS_20261130.md read only). Code aliases ->
ids: raw -> direct, T_global -> temp1, T_view -> pvtemp, A_s3 -> headA, D_s3 -> headD, L_s3 -> perlevel_state (the
state-dependent per-level head), Lc_s3 -> perlevel_const (the constant per-level head). Settings: S0 in-domain; S1,
S2, S3 = LSVQ, NExT-QA counts, Perception Test counts held out (every fit and the held-out validation rescaling on the
other two datasets only) -> lsvq_lodo, nextqa_counts_lodo, pt_counts_lodo. Cell: the stored 'grid' part (the 10
training views pooled with equal row weight).
Anchors (exact unless stated): S0 raw / A_s3 / D_s3 (and T_global) equal the existing pub.score.<set>.{direct,
headA,headD,temp1}.grid.log_loss; S1/S2 raw equal the in-domain direct readout (no fit is involved); the existing
pub.score.pt_counts_lodo.{direct,temp1,headA,headD}.grid.log_loss equal S3; each stored bootstrap point of
per-level minus Head D equals the difference of the two held-out cells (1e-12); each stored 16f-minus-0f point equals
mean_full_d - mean_none, which equal S0's per-view log losses (1e-12); S3 holds no per-level head and states why.
Not imported: the addendum's constant train prior (1.008 / 1.328 / 1.410) and every difference against it (a
different definition from the oracle constant guess pub.score.<set>.const, which stays the constant-guess reference);
no "best temperature" id (nothing stored is labelled best; both temperatures are given).
Also promoted: bench.score.perlevel.{pool016,f30}.log_loss from out/bench_tables_grid.json, every field verbatim
except paper_term, which now says "constant per-level head" (the benchmark stored only p__Lc_s3).
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/addendum_numbers.py
"""
import copy
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402

SCRIPT = "paper/verify/addendum_numbers.py"
NUMBERS = "addendum_numbers.json"
ADD = os.path.join(vc.ROOT, "exp1_wrapup_20261130", "results", "addendum_results.json")
SRC = vc.rel(ADD)
SECTION = "§6"
SETS = {"lsvq": "test/lsvq", "nextqa_counts": "test/nextqa", "pt_counts": "test/perception_test"}
SET_TERM = {"lsvq": "LSVQ", "nextqa_counts": "NExT-QA counts", "pt_counts": "Perception Test counts"}
LODO = {"S1": "lsvq_lodo", "S2": "nextqa_counts_lodo", "S3": "pt_counts_lodo"}
HELD = {"S1": "lsvq", "S2": "nextqa_counts", "S3": "pt_counts"}
JUDGE = {"direct": "raw", "temp1": "T_global", "pvtemp": "T_view", "headA": "A_s3", "headD": "D_s3",
         "perlevel_state": "L_s3", "perlevel_const": "Lc_s3"}
# the variant terms of the existing ids (public_numbers.VAR_TERM; Score's 1-Temp is the ordered cumulative form)
TERM = {"direct": "direct readout", "temp1": "1-Temp (ordered cumulative form)", "pvtemp": "per-view temperature",
        "headA": "Head A",
        "headD": "Head D", "perlevel_state": "state-dependent per-level head",
        "perlevel_const": "constant per-level head"}
HELD_OUT_VARIANTS = ("direct", "temp1", "pvtemp", "headA", "headD", "perlevel_state", "perlevel_const")
GRID = "pooled over the 10 training views"
GRID_RECIPE = ("stored 'grid' part: the rows of the 10 training views (16f/8f/4f full, left/right halves at the three "
               "densities, 0f) pooled with equal row weight; mean -log p(label), p clipped at 1e-12")
BENCH_PERLEVEL = ("bench.score.perlevel.pool016.log_loss", "bench.score.perlevel.f30.log_loss")


# the held-out phrasing of the existing pt_counts_lodo ids and the in-domain role phrases of the existing in-domain ids
# (public_numbers.DATA_TERM and ROLE)
LODO_SHORT = {"lsvq": "LSVQ", "nextqa_counts": "NExT-QA", "pt_counts": "Perception Test"}
IN_DOMAIN_ROLE = {"lsvq": "in-domain", "nextqa_counts": "in-domain",
                  "pt_counts": "in-domain for the full-train heads, out-of-domain for KL-LoRA and its controls"}


def lodo_term(sk):
    h = HELD[sk]
    return "%s test, leave-one-dataset-out (%s held out) (out-of-domain (held out))" % (SET_TERM[h], LODO_SHORT[h])


def lodo_recipe(sk):
    h = HELD[sk]
    rest = " + ".join(SET_TERM[x] for x in SET_TERM if x != h)
    return ("leave-one-dataset-out addendum (%s: heads refitted on %s, %s held out; zero-shot: the held-out set is "
            "never touched before testing); post hoc" % (sk, rest, SET_TERM[h]))


def main():
    pc.log("addendum_numbers: start")
    A = pc.read_json(ADD)
    held = pc.other_numbers((NUMBERS,))
    grid = pc.load_grids()
    S0 = A["S0"]["sets"]
    lines = []
    # ---- anchors
    for s, name in SETS.items():
        g = S0[name]["metrics"]
        for v in ("direct", "headA", "headD", "temp1"):
            vid = "pub.score.%s.%s.grid.log_loss" % (s, v)
            a, b = g[JUDGE[v]]["grid"]["log_loss"], held[vid][1]["value"]
            pc.require(a == b, "in-domain %s: addendum %r vs %s %r (difference %r)" % (v, a, vid, b, a - b))
        lines.append("anchor S0 %s: direct, headA, headD, temp1 grid log loss equal the existing ids exactly" % s)
    for sk in ("S1", "S2"):
        name = SETS[HELD[sk]]
        pc.require(A[sk]["held_out"] == {"S1": "lsvq", "S2": "nextqa"}[sk], "%s holds out %r" % (sk, A[sk]["held_out"]))
        g = A[sk]["sets"][name]["metrics"]
        pc.require(g["raw"]["grid"]["log_loss"] == S0[name]["metrics"]["raw"]["grid"]["log_loss"],
                   "%s: the held-out direct readout differs from the in-domain one" % sk)
        pc.require(g["raw"]["grid"]["n"] == {"S1": 10000, "S2": 3030}[sk], "%s: grid rows %r" % (sk, g["raw"]["grid"]))
    lines.append("anchor S1/S2: the held-out direct readout equals the in-domain one exactly (no fit is involved)")
    g3 = A["S3"]["sets"][SETS["pt_counts"]]["metrics"]
    for v in ("direct", "temp1", "headA", "headD"):
        vid = "pub.score.pt_counts_lodo.%s.grid.log_loss" % v
        pc.require(held[vid][1]["value"] == g3[JUDGE[v]]["grid"]["log_loss"],
                   "%s %r vs S3 %r" % (vid, held[vid][1]["value"], g3[JUDGE[v]]["grid"]["log_loss"]))
    ne = A["S3"].get("not_estimable", {}).get("reason", "")
    pc.require("L_s3" not in g3 and "Lc_s3" not in g3 and ne.startswith("not estimable"),
               "S3 should hold no per-level head and a not-estimable reason")
    lines.append("anchor S3: the existing pt_counts_lodo direct/temp1/headA/headD ids equal S3 exactly; no per-level "
                 "head is stored (%s)" % ne[:60])
    R2 = A["bootstrap"]["R2"]
    for v, code in (("perlevel_state", "L_s3"), ("perlevel_const", "Lc_s3")):
        for sk in ("S1", "S2"):
            name = SETS[HELD[sk]]
            b = R2[code]["minus_D_s3"][name]
            g = A[sk]["sets"][name]["metrics"]
            d = g[code]["grid"]["log_loss"] - g["D_s3"]["grid"]["log_loss"]
            pc.require(abs(b["point"] - d) <= 1e-12 and b["n"] == g[code]["grid"]["n"],
                       "R2 %s minus D_s3 on %s: point %r vs cell difference %r" % (code, name, b["point"], d))
        fd = R2[code]["full_d_minus_none"]
        m = S0[SETS["lsvq"]]["metrics"][code]
        pc.require(abs(fd["point"] - (fd["mean_full_d"] - fd["mean_none"])) <= 1e-12 and
                   abs(fd["mean_full_d"] - m["full_d"]["log_loss"]) <= 1e-12 and
                   abs(fd["mean_none"] - m["none"]["log_loss"]) <= 1e-12, "R2 %s full_d - none" % code)
    fd = R2["D_s3_full_d_minus_none_reference"]
    m = S0[SETS["lsvq"]]["metrics"]["D_s3"]
    pc.require(abs(fd["point"] - (fd["mean_full_d"] - fd["mean_none"])) <= 1e-12 and
               abs(fd["mean_full_d"] - m["full_d"]["log_loss"]) <= 1e-12 and
               abs(fd["mean_none"] - m["none"]["log_loss"]) <= 1e-12, "R2 D_s3 full_d - none reference")
    lines.append("anchor R2: per-level minus Head D points equal the held-out cell differences (1e-12); 16f-minus-0f "
                 "points equal S0's per-view log losses (1e-12)")
    for x in lines:
        pc.log(x)

    E = []
    boot = "1,000 video resamples, seed 0 (eval_typed.boot_diff), as stored"
    # ---- in-domain per-level heads (S0)
    for s, name in SETS.items():
        for v in ("perlevel_state", "perlevel_const"):
            c = S0[name]["metrics"][JUDGE[v]]["grid"]
            E.append(vc.entry("pub.score.%s.%s.grid.log_loss" % (s, v), c["log_loss"],
                              "%s, Score, %s test (%s), %s, log loss" % (TERM[v], SET_TERM[s], IN_DOMAIN_ROLE[s],
                                                                         GRID), SRC,
                              "S0.sets.%s.metrics.%s.grid.log_loss" % (name, JUDGE[v]), GRID_RECIPE + "; addendum S0 "
                              "(fits on the train rows of all three datasets, held-out validation rescaling on their "
                              "val rows)", "post hoc", SECTION, SCRIPT, n=c["n"]))
    # ---- held-out zero-shot (S1, S2)
    for sk in ("S1", "S2"):
        name = SETS[HELD[sk]]
        g = A[sk]["sets"][name]["metrics"]
        for v in HELD_OUT_VARIANTS:
            c = g[JUDGE[v]]["grid"]
            note = ""
            if v == "direct":
                note = "identical to the in-domain direct readout (no fit is involved)"
            elif v in ("temp1", "pvtemp"):
                o = g["T_view" if v == "temp1" else "T_global"]["grid"]["log_loss"]
                note = "the other temperature: %r (lower of the two: %s)" % (
                    o, "this one" if c["log_loss"] < o else ("pvtemp" if v == "temp1" else "temp1"))
            E.append(vc.entry("pub.score.%s.%s.grid.log_loss" % (LODO[sk], v), c["log_loss"],
                              "%s, Score, %s, %s, log loss" % (TERM[v], lodo_term(sk), GRID), SRC,
                              "%s.sets.%s.metrics.%s.grid.log_loss" % (sk, name, JUDGE[v]), GRID_RECIPE + "; " +
                              lodo_recipe(sk),
                              "post hoc", SECTION, SCRIPT, n=c["n"], note=note))
        for v, code in (("perlevel_state", "L_s3"), ("perlevel_const", "Lc_s3")):
            b = R2[code]["minus_D_s3"][name]
            E.append(vc.entry("pub.score.%s.diff_%s_headD.grid.log_loss" % (LODO[sk], v), b["point"],
                              "%s minus Head D, Score, %s, %s, log loss difference" % (TERM[v], lodo_term(sk), GRID),
                              SRC, "bootstrap.R2.%s.minus_D_s3.%s" % (code, name),
                              "paired per row (%s minus Head D) over the held-out grid rows; %s; %s" % (
                                  TERM[v], boot, lodo_recipe(sk)), "post hoc", SECTION, SCRIPT,
                              n=b["n"], ci95=b["ci95"], ci_unit="video",
                              note="equals the difference of the two held-out cells (1e-12)"))
    # ---- Perception Test counts held out (S3): existing ids reused; the per-level heads are not estimable
    c = g3["T_view"]["grid"]
    E.append(vc.entry("pub.score.pt_counts_lodo.pvtemp.grid.log_loss", c["log_loss"],
                      "per-view temperature, Score, %s, %s, log loss" % (lodo_term("S3"), GRID), SRC,
                      "S3.sets.test/perception_test.metrics.T_view.grid.log_loss",
                      GRID_RECIPE + "; " + lodo_recipe("S3"), "post hoc", SECTION, SCRIPT, n=c["n"],
                      note="added beside the existing pt_counts_lodo direct/temp1/headA/headD ids (which equal S3 "
                           "exactly) so all three held-out sets carry both temperatures"))
    for v in ("perlevel_state", "perlevel_const"):
        E.append(vc.entry("pub.score.pt_counts_lodo.%s.grid.log_loss" % v, "not estimable",
                          "%s, Score, %s, %s, log loss" % (TERM[v], lodo_term("S3"), GRID), SRC,
                          "S3.not_estimable.reason", "no fit: %s" % ne, "post hoc", SECTION, SCRIPT,
                          note="with Perception Test counts held out, the training rows hold no label at level 1 "
                               "(STEP1_RESULTS_20261130.md; errata A1)"))
    # ---- in-domain LSVQ differences that are stored: 16f minus 0f per head (R2 rule b)
    for v, key in (("perlevel_state", ("L_s3", "full_d_minus_none")), ("perlevel_const", ("Lc_s3", "full_d_minus_none")),
                   ("headD", ("D_s3_full_d_minus_none_reference",))):
        b = R2[key[0]][key[1]] if len(key) == 2 else R2[key[0]]
        E.append(vc.entry("pub.score.lsvq.%s.diff_f16_f0.log_loss" % v, b["point"],
                          "%s, Score, LSVQ test, 16-frame full view minus 0 frames, log loss difference" %
                          TERM[v], SRC, "bootstrap.R2.%s" % ".".join(key), "paired per item (16-frame full view minus "
                          "0 frames) over the 1,000 LSVQ test items, addendum S0; %s" % boot, "post hoc", SECTION,
                          SCRIPT, n=b["n"], ci95=b["ci95"], ci_unit="video",
                          note="16f %r, 0f %r (equal S0's per-view log losses); the stored in-domain per-level minus "
                               "Head D difference does not exist (only the held-out ones are stored)" % (
                                   b["mean_full_d"], b["mean_none"])))
    # ---- the benchmark's constant per-level head: promoted, paper_term changed only
    for i in BENCH_PERLEVEL:
        pc.require(i in grid and i not in held, "%s: not in the tables grid, or already held by %s" % (
            i, held.get(i, ("?",))[0]))
        e = copy.deepcopy(grid[i])
        old = e["paper_term"]
        pc.require(old.startswith("per-level ordinal Score head (Lc, full-train fit), "), "%s: paper_term %r" % (i, old))
        e["paper_term"] = old.replace("per-level ordinal Score head (Lc, full-train fit)",
                                      "constant per-level head (full-train fit)", 1)
        diff = sorted(k for k in e if e[k] != grid[i][k])
        pc.require(diff == ["paper_term"], "%s: fields changed besides paper_term: %s" % (i, diff))
        E.append(e)
        pc.log("promoted %s = %r (paper_term only changed: %r -> %r)" % (i, e["value"], old, e["paper_term"]))
    for w in pc.write_all(NUMBERS, E):
        pc.log("wrote %s" % vc.rel(w))
    pc.log("addendum_numbers: %d entries" % len(E))


if __name__ == "__main__":
    pc.run_main(main)
