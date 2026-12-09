#!/usr/bin/env python3
"""Coder P, part B: configuration facts of the paper (Sec. 3.4, 5.1, 6), the pre-registration hashes and times, the
KL-LoRA verdict, and the Table 1 split inventory, read from the stored artifacts (CPU only; nothing is fitted).

  cd <project root>
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/config_numbers.py \
       > paper/verify/logs/config_numbers.log 2>&1

Output: paper/verify/out/config_numbers.json (INTERFACE.md section 1 entries), written only after every consistency
check passed (a failed check exits 1 and writes nothing).

How each kind of number is read:
- parameter counts: the stored head records of the full-train fits (results_typed.json, fit.heads.<A|D>.names) plus the
  held-out validation rescaling parameters (T and c for the ordered Yes/No and Score heads, T only for Choice, whose c
  is fixed at 0); the PCA-64 map is not counted (it is fitted without labels).
- code constants (LoRA, trainer, readout): parsed from the source files with ast (no project module is executed except
  vcdm_typed/heads_typed.py, imported read-only as public_numbers.py does) and cross-checked against run records.
- splits: item and video sets from the item files, the KL-LoRA role files and the matched control's stored fit and
  rescaling keys; every count is checked against the counts the runs recorded.
- times: file modification times on disk and the times the runs logged (not cryptographic timestamps); TZ is
  America/Chicago, the cluster's zone.
- frame-count flags (Table 3's 30f marker): the benchmark scorer's stored list of heads that read frames/16, checked
  against its gate record, the module constant and the stored benchmark rows.
"""
import ast
import collections
import datetime
import glob
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
os.environ["TZ"] = "America/Chicago"
time.tzset()
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402

sys.path.insert(0, os.path.join(vc.ROOT, "vcdm_typed"))
import heads_typed as ht  # noqa: E402  (read-only; numpy only)

SCRIPT = "paper/verify/config_numbers.py"
R = vc.ROOT

FULL = {"choice": "vcdm_typed/results/mass_ch_20261129/results_typed.json",
        "noul": "vcdm_typed/results/mass_nu_20261129/results_typed.json",
        "score": "vcdm_typed/results/mass_sc_20261129/results_typed.json"}
RUNINFO = {"choice": "vcdm_typed/runs/mass_ch_20261129/typed_shard0of24_runinfo.json",
           "noul": "vcdm_typed/runs/mass_nu_20261129/typed_shard0of40_runinfo.json",
           "score": "vcdm_typed/runs/mass_sc_20261129/typed_shard0of48_runinfo.json"}
ITEMS_GLOB = "vcdm_typed/data/items_*.jsonl"
ITEMS_MANIFEST = "vcdm_typed/data/items_manifest.json"
ADD = "exp1_wrapup_20261130/results/addendum_results.json"
CTRL = "vcdm_lora/results/control_same_split/results.json"
CTRL_NPZ = "vcdm_lora/results/control_same_split/probs_%s.npz"
E2 = "vcdm_lora/results/eval_exp2/eval_train_20261130/results.json"
TRAIN_DONE = "vcdm_lora/runs/train_20261130/train_done.json"
TRAIN_RUNINFO = "vcdm_lora/runs/train_20261130/runinfo.json"
STEPS = "vcdm_lora/runs/train_20261130/steps.jsonl"
GATE = "vcdm_lora/logs/gate_report.json"
MANIFEST_E2 = "vcdm_lora/data/manifest_exp2.json"
SPLIT_E2 = "vcdm_lora/data/split_exp2.json"
ROLES = {r: "vcdm_lora/data/role_%s_exp2.jsonl" % r for r in ("train", "panel", "step3", "final")}
LORA_PY = "vcdm_lora/lora.py"
TRAIN_PY = "vcdm_lora/train_exp2.py"
MODEL_PY = "vcdm_lora/model_exp2.py"
READOUT_TYPED = "vcdm_typed/readout_typed.py"
VERDICT_MD = "vcdm_lora/EXP2_VERDICT_20261204.md"
SHARE_LOGS = "vcdm_typed/logs/share"
FILM_RESULTS = "film15_eval/results/results.json"           # the 500-clip benchmark scorer's stored output
FILM_GATE = "film15_eval/results/frozen_gate.json"
FROZEN_HEADS_PY = "film15_eval/frozen_heads.py"
FILM_RUN_A = "film15_eval/runs/run_a/typed_shard*of4.jsonl"
# benchmark variants (scorer name, id token, paper term); the scorer names are code aliases, never written to an entry
BENCH_VAR = (("raw", "direct", "direct readout"), ("T_global", "temp1", "1-Temp"), ("A_s3", "headA", "Head A"),
             ("D_s3", "headD", "Head D"), ("ctrl_D_s3", "mheadD", "matched Head D"), ("E2_s3", "kllora", "KL-LoRA"))

STRUCT = (("choice", "choice"), ("yesno", "noul"), ("score", "score"))     # paper structure, code type
STRUCT_TERM = {"choice": "Choice", "yesno": "Yes/No", "score": "Score"}
HEAD_TERM = {"headA": "Head A", "headD": "Head D"}

ENTRIES = []
CHECKS = collections.OrderedDict()          # message -> times checked


def p(path):
    return os.path.join(R, path)


def load(path):
    with open(p(path)) as f:
        return json.load(f)


def jsonl(path):
    with open(p(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


def check(cond, msg):
    """A consistency check between two artifacts: a failure means the script misreads them; stop, write nothing."""
    CHECKS[msg] = CHECKS.get(msg, 0) + 1
    if not cond:
        raise SystemExit("CHECK FAILED: " + msg)


def add(id_, value, term, source, keys, recipe, status, section, tree=None, note="", n=None, k=None):
    ENTRIES.append(vc.entry(id_, value, term, source, keys, recipe, status, section, SCRIPT, n=n, k=k,
                            tree_value=tree, note=note))


def module_consts(path):
    """({name: literal value} of the module-level assignments, module docstring), without executing the module."""
    with open(p(path)) as f:
        tree = ast.parse(f.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out, ast.get_docstring(tree) or ""


def iso(epoch):
    return time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(epoch))


def mtime(path):
    return os.stat(p(path)).st_mtime


def parse_iso(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z").timestamp()


# ------------------------------------------------------------------------------------------------ parameters

def head_params(full):
    """Per (structure, head): (fitted coefficients, rescaling parameters) from the stored head records."""
    out = {}
    for s, t in STRUCT:
        fit = full[t]["types"][t]["fit"]
        for kind, hid in (("A", "headA"), ("D", "headD")):
            h = fit["heads"][kind]
            names, theta, s3 = h["names"], h["theta"], h["step3"]
            check(len(names) == len(theta), "%s %s: names and theta have the same length" % (s, hid))
            slope = [x for x in names if x == "a0" or x.startswith(("a[", "v["))]
            offset = [x for x in names if x == "b0" or x.startswith(("b[", "w["))]
            pos = [x for x in names if x.startswith(("c_pos[", "d_pos["))]
            check(len(slope) + len(offset) + len(pos) == len(names), "%s %s: every name is slope, offset or position"
                  % (s, hid))
            dx = h["dx"]
            per = 4 if kind == "A" else dx                       # 4 view-record features, or the PCA-64 state
            check(len(slope) == 1 + per, "%s %s: slope = a0 + %d weights" % (s, hid, per))
            if t == "choice":
                check(not offset and len(pos) == 2 * (h["n_pos"] - 1) == 8,
                      "%s %s: no offset, c_pos and d_pos for B-E" % (s, hid))
                check(s3["c"] == 0.0 and s3["c_fitted"] == 0.0, "%s %s: Choice rescaling has no bias (c = 0)" % (s, hid))
                n_rescale = 1
            else:
                check(len(offset) == 1 + per and not pos, "%s %s: offset = b0 + %d weights" % (s, hid, per))
                n_rescale = 2
            out[(s, hid)] = (len(theta), n_rescale, h, fit)
    return out


def params_section(full):
    hp = head_params(full)
    src = ", ".join(sorted(set(FULL.values())))
    total_d = 0
    for (s, hid), (n_fit, n_res, h, fit) in sorted(hp.items()):
        n_all = n_fit + n_res
        if hid == "headD":
            total_d += n_all
        tree, sec = (("14", "§6") if (s, hid) == ("choice", "headA") else (None, "§3.4"))
        add("config.heads.params.%s.%s" % (s, hid), n_all,
            "%s trainable parameters, %s (fitted coefficients + held-out validation rescaling)" % (HEAD_TERM[hid],
                                                                                                    STRUCT_TERM[s]),
            FULL[STRUCT_T[s]], "types.%s.fit.heads.%s.names; .step3.{T,c}" % (STRUCT_T[s], hid[-1]),
            "len(names) = %d fitted coefficients (%s) + %d rescaling parameter%s (%s); the unlabeled PCA-64 map is "
            "not counted" % (n_fit, "slope a0 + 4 view-record weights" + (" + offset b0 + 4" if s != "choice" else "")
                             + (" + c_pos/d_pos for B-E (8)" if s == "choice" else "")
                             if hid == "headA" else
                             "slope a0 + 64 state weights" + (" + offset b0 + 64" if s != "choice" else "")
                             + (" + c_pos/d_pos for B-E (8)" if s == "choice" else ""),
                             n_res, "" if n_res == 1 else "s", "T only: Choice has no bias" if n_res == 1 else "T and c"),
            "config", sec, tree=tree)
    a = [hp[(s, "headA")][0] + hp[(s, "headA")][1] for s, _ in STRUCT]
    d = [hp[(s, "headD")][0] + hp[(s, "headD")][1] for s, _ in STRUCT]
    conv = ("counted as fitted coefficients plus held-out validation rescaling parameters (T and c; T only for "
            "Choice), the convention under which Head D totals 338")
    add("config.heads.params.headA.min", min(a), "Head A parameters, smallest per structure", src,
        "types.<t>.fit.heads.A", conv + "; per structure Choice/Yes-No/Score = %d/%d/%d" % tuple(a), "config", "§3.4",
        tree="11", note="The tree's 11 matches no single convention: without c Yes/No and Score have 11 but Head D "
                        "would total 336, not 338; without any rescaling parameter they have 10.")
    add("config.heads.params.headA.max", max(a), "Head A parameters, largest per structure", src,
        "types.<t>.fit.heads.A", conv, "config", "§3.4", tree="14")
    add("config.heads.params.headD.min", min(d), "Head D parameters, smallest per structure", src,
        "types.<t>.fit.heads.D", conv + "; per structure Choice/Yes-No/Score = %d/%d/%d" % tuple(d), "config", "§3.4",
        tree="74")
    add("config.heads.params.headD.max", max(d), "Head D parameters, largest per structure", src,
        "types.<t>.fit.heads.D", conv, "config", "§3.4", tree="132")
    add("config.heads.params.headD.total", total_d, "Head D parameters, total over the three structures", src,
        "types.<t>.fit.heads.D", conv + "; %d + %d + %d" % tuple(d), "config", "§3.4", tree="338",
        note="Without the rescaling parameters the total is %d." % sum(hp[(s, "headD")][0] for s, _ in STRUCT))
    return hp


STRUCT_T = dict(STRUCT)


# ------------------------------------------------------------------------------------------------ head and readout config

def heads_config(full, hp):
    srcs = ", ".join(sorted(set(FULL.values())))
    npca = sorted({full[t]["types"][t]["fit"]["states"]["n_pca"] for _, t in STRUCT})
    check(npca == [ht.N_PCA] == [64], "every stored state map has n_pca = heads_typed.N_PCA = 64")
    add("config.heads.pca_dims", 64, "PCA dimensions of the hidden-state compression (unlabeled, training rows)",
        srcs + ", vcdm_typed/heads_typed.py", "types.<t>.fit.states.{n_pca,fitted_on}; N_PCA",
        "n_pca of every stored state map; fitted on the training rows of the structure, all views, without labels",
        "config", "§3.4", tree="64")
    floors = {(s, hid): hp[(s, hid)][2]["floor"] for s, _ in STRUCT for hid in ("headA", "headD")}
    check(all(floors[(s, h)] == ht.SLOPE_FLOOR == 0.05 for s in ("yesno", "score") for h in ("headA", "headD"))
          and floors[("choice", "headA")] is None and floors[("choice", "headD")] is None,
          "the slope floor 0.05 is on the Yes/No and Score heads; Choice heads record no floor")
    add("config.heads.slope_floor", ht.SLOPE_FLOOR, "slope floor of the frozen heads at prediction, max(slope, 0.05)",
        srcs + ", vcdm_typed/heads_typed.py", "types.<t>.fit.heads.<A|D>.floor; SLOPE_FLOOR",
        "heads_typed.SLOPE_FLOOR; the stored heads carry floor 0.05 for Yes/No and Score and none for Choice",
        "config", "§3.4", tree="0.05",
        note="Applies to the Yes/No and Score heads (ordered form) only; Choice slopes are not floored (the share of "
             "rows with slope <= 0 is reported instead).")
    folds = set()
    for s, t in STRUCT:
        cv = hp[(s, "headD")][2]["cv"]
        m = re.match(r"(\d+) folds by video", cv["folds"])
        check(m is not None, "%s Head D cv.folds names the folds" % s)
        folds.add(int(m.group(1)))
        check(hp[(s, "headA")][2]["lam"] == 0.0 and hp[(s, "headA")][2]["cv"] is None,
              "%s Head A is unpenalised (lam 0, no CV)" % s)
        lam = hp[(s, "headD")][2]["lam"]
        check(lam == cv["lambda_grid"][cv["lambda_index"]], "%s Head D lam is the CV choice" % s)
        add("config.heads.lambda.%s.headD" % s, lam, "L2 penalty of Head D chosen by 5-fold video-grouped CV, %s"
            % STRUCT_TERM[s], FULL[t], "types.%s.fit.heads.D.{lam,cv}" % t,
            "the grid value with the lowest pooled out-of-fold loss (grid 1e-3 ... 10, 9 log-spaced values)%s"
            % ("; on the grid edge" if cv["lambda_on_grid_edge"] else ""), "config", "§3.4")
    check(folds == {5} and ht.N_INNER == 5, "the inner CV has 5 video-grouped folds")
    add("config.heads.cv_folds", 5, "folds of the video-grouped cross-validation that picks the L2 penalty",
        srcs + ", vcdm_typed/heads_typed.py", "types.<t>.fit.heads.D.cv.folds; N_INNER",
        "\"5 folds by video, SHA-256 of 'inner5|<video_id>', rank mod 5\"", "config", "§3.4", tree="5",
        note="Only Head D has a penalty; Head A is unpenalised (lam 0, no CV).")
    add("config.heads.lambda.headA", 0.0, "L2 penalty of Head A", srcs, "types.<t>.fit.heads.A.{lam,cv}",
        "lam 0.0 and cv null in every stored Head A (only state weights are penalised)", "config", "§3.4")
    add("config.heads.choice.position_params", 8, "Choice option-position parameters c_pos(i), d_pos(i), i = B..E",
        FULL["choice"], "types.choice.fit.heads.<A|D>.names",
        "names c_pos[B..E] and d_pos[B..E]; letter A is the anchor (c_pos(A) = d_pos(A) = 0)", "config", "§3.4")
    form = "c_pos(i) + d_pos(i) * (1 - n_frames/16)"
    check(form in (ht.__doc__ or ""), "heads_typed docstring states the Choice position term")
    add("config.heads.choice.position_form", form, "Choice option-position term", "vcdm_typed/heads_typed.py",
        "module docstring (choice form)", "quoted from the module docstring: l_i = slope * z_i + " + form,
        "config", "§3.4", note="The tree prints the same term as c_pos(i) + d_pos(i)*(1 - n_frames/16).")

    # readout: layer, spellings, prefill
    infos = {t: load(RUNINFO[t]) for _, t in STRUCT}
    check(all(ht.STATE_LAYER in infos[t]["hidden_layers"] for t in infos) and ht.STATE_LAYER == 28,
          "the runs stored layer 28 and the heads read layer 28")
    add("config.readout.state_layer", ht.STATE_LAYER, "decoder layer of the answer-position hidden state",
        "vcdm_typed/heads_typed.py, " + RUNINFO["score"], "STATE_LAYER; hidden_layers, hidden_layers_note",
        "heads_typed.STATE_LAYER; runinfo: " + infos["score"]["hidden_layers_note"], "config", "§3.4", tree="28")
    cand = {"choice": infos["choice"]["candidate_tokens"]["choice"], "yesno": infos["noul"]["candidate_tokens"]["noul"],
            "score": infos["score"]["candidate_tokens"]["score"]}
    desc = {}
    for s, c in cand.items():
        spell = [[sp for sp, _ in v] for v in c.values()]
        n = sorted({len(x) for x in spell})
        check(len(n) == 1, "%s: every candidate has the same number of spellings" % s)
        plain = all(any(not sp.startswith(" ") for sp in x) for x in spell)
        space = all(any(sp.startswith(" ") for sp in x) for x in spell)
        cases = sorted({sp.strip() for x in spell for sp in x})
        if s == "choice":
            check(n == [2] and plain and space, "Choice letters: plain and space-prefixed")
            desc[s] = "plain and space-prefixed"
        elif s == "yesno":
            check(n == [6] and plain and space, "Yes/No: six spellings, plain and space-prefixed")
            desc[s] = "plain and space-prefixed, three cases each (%s)" % ", ".join(cases)
        else:
            check(n == [1] and plain and not space, "Score digits: the plain digit only")
            desc[s] = "plain digit only (a space-prefixed digit is two tokens)"
        add("config.readout.spellings.%s" % s, desc[s], "token spellings summed into each %s candidate"
            % STRUCT_TERM[s], RUNINFO[STRUCT_T[s]], "candidate_tokens.%s" % STRUCT_T[s],
            "spellings recorded by the readout run: " + "; ".join("%s: %s" % (k, ", ".join(repr(sp) for sp, _ in v))
                                                                   for k, v in sorted(c.items())),
            "config", "§3.4", tree="plain and space-prefixed",
            note="The tree's wording fits Choice; Yes/No also sums the upper- and lower-case spellings and Score "
                 "reads the plain digit only." if s != "choice" else "")
    prefill = infos["score"]["prompts"]["assistant_prefill"]["score"]
    rt, _ = module_consts(READOUT_TYPED)
    check(prefill == rt["SCORE_PREFILL"] == "Answer: ", "the Score prefill recorded by the run is SCORE_PREFILL")
    add("config.readout.score_prefill", prefill, "text that starts the Score answer turn", RUNINFO["score"],
        "prompts.assistant_prefill.score; readout_typed.SCORE_PREFILL",
        "recorded by the Score readout run (Choice and Yes/No have no prefill)", "config", "§3.4", tree="Answer: ")


# ------------------------------------------------------------------------------------------------ LoRA

def lora_config():
    lc, ldoc = module_consts(LORA_PY)
    tc, tdoc = module_consts(TRAIN_PY)
    with open(p(MODEL_PY)) as f:
        msrc = f.read()
    done, info, gate, e2 = load(TRAIN_DONE), load(TRAIN_RUNINFO), load(GATE), load(E2)
    n_steps = sum(1 for _ in open(p(STEPS)))
    n_mod = gate["checks"]["G1"]["lora_modules"]
    targets = lc["TARGETS"]
    check(n_mod == len(targets) * 28 and "7 x 28 = 196 modules" in msrc and "28 decoder layers" in ldoc,
          "196 LoRA modules = 7 projections x 28 decoder layers (gate record, model_exp2 and lora docstrings)")
    check("lora.freeze_base (every base parameter requires_grad False)" in msrc,
          "model_exp2 freezes every base parameter")
    src = "%s, %s, %s" % (LORA_PY, MODEL_PY, GATE)
    add("config.lora.rank", lc["RANK"], "LoRA rank", LORA_PY, "RANK", "module constant", "config", "§3.4", tree="16")
    add("config.lora.alpha", lc["ALPHA"], "LoRA alpha", LORA_PY, "ALPHA", "module constant (scale alpha / r = 2)",
        "config", "§3.4", tree="32")
    add("config.lora.dropout", lc["DROPOUT"], "LoRA dropout (LoRA input path only)", LORA_PY, "DROPOUT",
        "module constant", "config", "§3.4", tree="0.05")
    add("config.lora.n_projections", len(targets), "linear projections with LoRA per decoder layer", LORA_PY,
        "TARGETS", "TARGETS = " + ", ".join(targets), "config", "§3.4", tree="7")
    add("config.lora.projections", ", ".join(targets), "linear projections with LoRA", LORA_PY, "TARGETS",
        "module constant", "config", "§3.4")
    add("config.lora.n_layers", n_mod // len(targets), "decoder layers with LoRA", src, "checks.G1.lora_modules",
        "gate record of %d wrapped modules / %d projections; model_exp2 wraps the 28 decoder layers of the language "
        "model only" % (n_mod, len(targets)), "config", "§3.4", tree="28")
    add("config.lora.n_modules", n_mod, "LoRA modules", GATE, "checks.G1.lora_modules", "recorded by the GPU gate run",
        "config", "§3.4")
    add("config.lora.frozen", "every base weight (vision encoder, multimodal projector, language model); only the "
        "LoRA A and B matrices train", "frozen parts", "%s, %s" % (MODEL_PY, LORA_PY), "freeze_base; wrap(layers)",
        "model_exp2 calls lora.freeze_base (every base parameter requires_grad False) and wraps only the decoder "
        "layers", "config", "§3.4")
    check(done["rows_trained"] == tc["R_TOTAL"] == 21000 and done["optimizer_steps"] == n_steps
          == tc["R_TOTAL"] // tc["ACCUM"], "21,000 rows / 8 per step = 2,625 steps = lines of steps.jsonl")
    add("config.lora.train_rows", done["rows_trained"], "sampled item-views KL-LoRA trained on", TRAIN_DONE,
        "rows_trained", "train_done.json; = R_TOTAL of train_exp2.py", "config", "§3.4", tree="21,000")
    add("config.lora.optimizer_steps", done["optimizer_steps"], "optimizer steps of KL-LoRA", TRAIN_DONE,
        "optimizer_steps", "train_done.json; = lines of steps.jsonl; = 21,000 rows / 8 rows per step", "config",
        "§3.4", tree="2,625")
    add("config.lora.rows_per_step", tc["ACCUM"], "item-views per optimizer step (gradient accumulation)", TRAIN_PY,
        "ACCUM", "module constant", "config", "§3.4")
    add("config.lora.learning_rate", repr(tc["LR"]), "learning rate (AdamW, 100 warm-up steps, cosine to 0.1 x)",
        TRAIN_PY, "LR, WARMUP, LR_FLOOR", "module constants: LR %r, WARMUP %d, LR_FLOOR %r" % (tc["LR"], tc["WARMUP"],
                                                                                            tc["LR_FLOOR"]),
        "config", "§3.4")
    add("config.lora.kl_weight", tc["BETA"], "weight of the KL anchor terms", TRAIN_PY, "BETA",
        "L = proper loss + BETA * (KL_nc + KL_mass + KL_text) (module docstring)", "config", "§3.4")
    perm = "a fresh uniform permutation of the 5 options"
    check(perm in tdoc, "the trainer permutes Choice options")
    add("config.lora.choice_permutation", perm + " per sampled row", "Choice option order during training", TRAIN_PY,
        "module docstring (sampling)", "quoted from the trainer docstring", "config", "§3.4")
    sl = "sum over k = 2..L of the binary log"
    check(sl in tdoc, "the trainer's Score loss is cumulative ordinal")
    add("config.lora.score_loss", "sum over thresholds k of the binary log loss of level >= k", "Score training loss",
        TRAIN_PY, "module docstring (proper)", "quoted in substance from the trainer docstring", "config", "§3.4")
    ctrl = load(CTRL)
    add("config.kllora.rescale_form", ctrl["settings"]["readings"]["step3_form"],
        "form of KL-LoRA's held-out validation rescaling (one temperature per structure)", CTRL,
        "settings.readings.step3_form", "quoted from the stored settings", "config", "§3.4")
    sel = done["selected"]
    q4 = e2["Q4"]
    check(sel["row"] == q4["selected_row"] == 17500 and abs(sel["drift"] - q4["drift_selected"]) < 1e-15,
          "train_done and the evaluation's Q4 agree on the selected checkpoint")
    check(tc["DRIFT_MAX"] == q4["limit"] == 0.10, "drift limit 0.10 in the trainer and the evaluation")
    check(done["stop_reason"] == "completed" and len(done["history"]) == 10, "training completed, 10 validations")
    best = min((h for h in done["history"] if h["drift"] <= tc["DRIFT_MAX"]), key=lambda h: (h["metric"], h["row"]))
    check(best["row"] == sel["row"], "the selected row is the best panel metric with drift <= 0.10")
    add("config.lora.selected_row", sel["row"], "selected KL-LoRA checkpoint (training row)", TRAIN_DONE,
        "selected.row", "best panel metric among validations with drift <= 0.10 (re-derived from history)", "config",
        "§3.4", tree="17,500")
    add("config.lora.selected.drift", sel["drift"], "caption drift at the selected checkpoint (nats per token)",
        TRAIN_DONE + ", " + E2, "selected.drift; Q4.drift_selected",
        "mean per-token NLL of the 100 stored greedy captions minus that at row 0", "measured", "§3.4", tree="+0.011")
    add("config.lora.drift_limit", tc["DRIFT_MAX"], "caption drift limit (nats per token)", TRAIN_PY + ", " + E2,
        "DRIFT_MAX; Q4.limit", "pre-registered stop rule (EXPECTATIONS_EXP2 section 2)", "pre-registered", "§3.4",
        tree="0.10")
    add("config.lora.patience", tc["PATIENCE"], "validations without improvement before stopping", TRAIN_PY,
        "PATIENCE", "pre-registered stop rule (EXPECTATIONS_EXP2 section 2); never triggered (stop: completed)",
        "pre-registered", "§3.4")
    add("config.lora.validation_every", tc["VAL_EVERY"], "training rows between validations", TRAIN_PY, "VAL_EVERY",
        "module constant; 10 validations (rows 0, 2,500, ..., 20,000, 21,000)", "config", "§3.4")
    pools = info["pools"]
    return pools


# ------------------------------------------------------------------------------------------------ pre-registration

def first_gpu_frozen():
    """Earliest start of a non-dry GPU job of the frozen readout (sentinel logs), and the earliest run launch."""
    first = None
    files = glob.glob(p(SHARE_LOGS + "/*.jsonl")) + glob.glob(p(SHARE_LOGS + "/dry/**/*.jsonl"), recursive=True)
    for f in sorted(files):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("kind") == "event" and r.get("event") == "start" and r.get("dry") is False:
                    if first is None or r["t"] < first[0]:
                        first = (r["t"], vc.rel(f))
                    break
    launches = []
    for f in glob.glob(p("vcdm_typed/runs/*/*runinfo*.json")):
        for L in load(vc.rel(f)).get("launches") or []:
            launches.append((L["started_epoch"], vc.rel(f)))
    return first, min(launches)


def first_gpu_kllora(gate):
    t_gate = parse_iso(gate["started"])
    launches = []
    for f in glob.glob(p("vcdm_lora/runs/*/runinfo.json")) + glob.glob(p("vcdm_lora/runs/*/*runinfo*.json")):
        for L in load(vc.rel(f)).get("launches") or []:
            if L.get("started"):
                launches.append(parse_iso(L["started"]))
    check(not launches or t_gate <= min(launches), "the gate is the first KL-LoRA GPU job")
    return t_gate


def prereg():
    items_manifest, gate, ctrl, e2, add_res = load(ITEMS_MANIFEST), load(GATE), load(CTRL), load(E2), load(ADD)
    g_frozen, l_frozen = first_gpu_frozen()
    t_kl = first_gpu_kllora(gate)
    add("config.prereg.frozen.first_gpu", iso(g_frozen[0]), "first GPU job of the frozen-head readout",
        g_frozen[1], "first {kind: event, event: start, dry: false}",
        "earliest non-dry GPU job start in vcdm_typed/logs/share (gate and smoke jobs); the first run launch in a "
        "runinfo is %s (%s)" % (iso(l_frozen[0]), l_frozen[1]), "config", "§5.1")
    add("config.prereg.kllora.first_gpu", iso(t_kl), "first GPU job of KL-LoRA (the gate job)", GATE, "started",
        "gate_report.json started; no KL-LoRA runinfo launch is earlier", "config", "§5.1")
    sha = {d: vc.sha256_file(p(d)) for d in (
        "vcdm_typed/SPEC.md", "vcdm_typed/EXPECTATIONS_20261128.md", "vcdm_typed/SPEC_ERRATA.md",
        "vcdm_lora/SPEC_EXP2.md", "vcdm_lora/EXPECTATIONS_EXP2_20261130.md", "vcdm_lora/ERRATA_EXP2.md",
        "exp1_wrapup_20261130/EXPECTATIONS_EXP1_ADDENDUM_20261130.md",
        "exp1_wrapup_20261130/ERRATA_EXP1_ADDENDUM_20261130.md")}

    def shafile(path):
        with open(p(path)) as f:
            return f.read().split()[0]

    def doc(exp, name, path, term, records, gpu_t, extra=""):
        """records: [(description, recorded hash, time of the record)]; the earliest record dates the hash."""
        cur = sha[path]
        ok = [r for r in records if r[1] == cur]
        bad = [r for r in records if r[1] != cur]
        add("config.prereg.%s.%s.sha256" % (exp, name), cur, term + ", SHA-256 of the file on disk", path, "sha256",
            "sha256 of the current file", "config", "§5.1")
        rec = "; ".join("%s (%s): %s" % (d, iso(t), "same hash" if h == cur else "DIFFERENT hash %s" % h[:12])
                        for d, h, t in records)
        add("config.prereg.%s.%s.records" % (exp, name), rec, term + ", hashes recorded elsewhere",
            ", ".join(sorted({d.split(" ")[0] for d, _, _ in records})), "recorded sha256", "each record of the "
            "file's hash with the time of the record (file modification time or the time the run logged)",
            "config", "§5.1")
        dated = min([(t, "the record in " + d) for d, _, t in ok] + [(mtime(path), "its modification time")])
        if bad:
            verdict = ("no: the file changed after its earliest hash record; current file last modified %s"
                       % iso(mtime(path)))
        elif gpu_t is None:
            verdict = "not applicable (CPU only); dated %s by %s" % (iso(dated[0]), dated[1])
        else:
            verdict = ("%s: dated %s by %s; first GPU job %s" % ("yes" if dated[0] < gpu_t else "no", iso(dated[0]),
                                                                 dated[1], iso(gpu_t)))
        add("config.prereg.%s.%s.before_gpu" % (exp, name), verdict + extra, term + ", hashed before the first GPU "
            "job", path, "mtime; recorded hashes", "the earliest record whose hash equals the current file, against "
            "the first GPU job of the experiment", "config", "§5.1")

    t_frozen = g_frozen[0]
    with open(p("vcdm_typed/SPEC_ERRATA.md")) as f:
        errata = f.read()
    check("\nE8 (2026-11-29, " in errata and "\nE9 (2026-11-29 00:50, " in errata,
          "the frozen-head errata date E8 and E9 on 2026-11-29")
    doc("frozen", "spec", "vcdm_typed/SPEC.md", "frozen-head specification",
        [("vcdm_typed/SPEC.sha256", shafile("vcdm_typed/SPEC.sha256"), mtime("vcdm_typed/SPEC.sha256")),
         ("vcdm_typed/data/items_manifest.json spec_sha256", items_manifest["spec_sha256"],
          parse_iso(items_manifest["built"]))], t_frozen)
    doc("frozen", "expectations", "vcdm_typed/EXPECTATIONS_20261128.md", "frozen-head expectations",
        [("vcdm_typed/EXPECTATIONS_20261128.sha256", shafile("vcdm_typed/EXPECTATIONS_20261128.sha256"),
          mtime("vcdm_typed/EXPECTATIONS_20261128.sha256"))], t_frozen,
        extra="; the .sha256 file is the only record of this hash")
    doc("frozen", "errata", "vcdm_typed/SPEC_ERRATA.md", "frozen-head specification errata",
        [("vcdm_typed/data/items_manifest.json errata_sha256", items_manifest["errata_sha256"],
          parse_iso(items_manifest["built"]))], t_frozen,
        extra="; errata E8 and E9 are dated 2026-11-29 (E9 00:50: the Score 'Answer: ' prefill, from a GPU gate "
              "run, before the Score readout run)")
    doc("kllora", "spec", "vcdm_lora/SPEC_EXP2.md", "KL-LoRA specification",
        [("vcdm_lora/SPEC_EXP2.sha256", shafile("vcdm_lora/SPEC_EXP2.sha256"), mtime("vcdm_lora/SPEC_EXP2.sha256")),
         ("vcdm_lora/logs/gate_report.json spec_sha256", gate["spec_sha256"], parse_iso(gate["started"]))], t_kl)
    doc("kllora", "expectations", "vcdm_lora/EXPECTATIONS_EXP2_20261130.md", "KL-LoRA expectations (verdict ladder)",
        [("vcdm_lora/EXPECTATIONS_EXP2_20261130.sha256", shafile("vcdm_lora/EXPECTATIONS_EXP2_20261130.sha256"),
          mtime("vcdm_lora/EXPECTATIONS_EXP2_20261130.sha256")),
         ("vcdm_lora/logs/gate_report.json expectations_sha256", gate["expectations_sha256"],
          parse_iso(gate["started"]))], t_kl)
    doc("kllora", "errata", "vcdm_lora/ERRATA_EXP2.md", "KL-LoRA errata",
        [("vcdm_lora/results/control_same_split/results.json settings.frozen_sha256",
          ctrl["settings"]["frozen_sha256"]["ERRATA_EXP2.md"], mtime(CTRL))], t_kl,
        extra="; no .sha256 file: dated by its modification time %s" % iso(mtime("vcdm_lora/ERRATA_EXP2.md")))
    spec = add_res["spec"]
    doc("addendum", "expectations", "exp1_wrapup_20261130/EXPECTATIONS_EXP1_ADDENDUM_20261130.md",
        "addendum expectations",
        [("exp1_wrapup_20261130/EXPECTATIONS_EXP1_ADDENDUM_20261130.sha256",
          shafile("exp1_wrapup_20261130/EXPECTATIONS_EXP1_ADDENDUM_20261130.sha256"),
          mtime("exp1_wrapup_20261130/EXPECTATIONS_EXP1_ADDENDUM_20261130.sha256")),
         ("exp1_wrapup_20261130/results/addendum_results.json spec.expectations.sha256_recorded",
          spec["expectations"]["sha256_recorded"], mtime(ADD))], None,
        extra="; earliest run log written %s" % iso(min(mtime(vc.rel(f)) for f in glob.glob(
            p("exp1_wrapup_20261130/out/*.log")) if not f.endswith("build_snapshot.log"))))
    doc("addendum", "errata", "exp1_wrapup_20261130/ERRATA_EXP1_ADDENDUM_20261130.md", "addendum errata",
        [("exp1_wrapup_20261130/ERRATA_EXP1_ADDENDUM_20261130.sha256",
          shafile("exp1_wrapup_20261130/ERRATA_EXP1_ADDENDUM_20261130.sha256"),
          mtime("exp1_wrapup_20261130/ERRATA_EXP1_ADDENDUM_20261130.sha256"))], None,
        extra="; written after a run that stopped before any new head was fitted")


# ------------------------------------------------------------------------------------------------ verdict

def verdict():
    e2 = load(E2)
    rule = e2["rules"]["overall"]["verdict"]
    with open(p(VERDICT_MD)) as f:
        text = f.read()
    m = re.search(r'report \*\*"([^"]+)"\*\*', text)
    check(m is not None, "the verdict note names the reported label")
    label = m.group(1)
    check(label.startswith(rule), "the reported label extends the rule output")
    add("config.kllora.verdict.rule_output", rule, "KL-LoRA aggregate verdict produced by the pre-registered ladder", E2,
        "rules.overall.verdict", "stored output of eval/verdicts.py", "pre-registered", "§5.1")
    add("config.kllora.verdict.reported", label, "KL-LoRA aggregate verdict as reported", VERDICT_MD,
        "Ruling (2026-12-04)", "quoted from the ruling; '(mechanical)' marks it as the ladder's label, not a finding "
        "of no gains", "post hoc", "§5.1", tree="no gain (mechanical)",
        note="The stored rule output is '%s'; '(mechanical)' was added by the 2026-12-04 ruling." % rule)
    lines = ("The flaw: **the ladder is not monotone.**",
             "- So a better Q1 outcome produced a weaker label. The ladder was written before any result, and the "
             "defect was missed")
    for ln in lines:
        check(ln in text, "the verdict note contains: " + ln[:40])
    add("config.kllora.verdict.flaw", "the ladder is not monotone: Q1 passing for Choice ruled out 'improves "
        "calibration, not evidence sensitivity', Q3 failing on VideoCon ruled out 'adds evidence-sensitive "
        "calibration', so the result fell through to 'no gain'; a better Q1 outcome produced a weaker label",
        "flaw of the pre-registered verdict rule", VERDICT_MD, "The flaw in the pre-registered verdict rule",
        "condensed from the note's own sentences (its text uses code aliases, so it is not pasted verbatim)",
        "post hoc", "§5.1")


def frame_feature():
    """Which frozen heads read the frame count (frames/16), so that Table 3 can mark their 30f numbers as
    extrapolated: the benchmark scorer's stored list, checked against its gate record, the module constant and the
    frame counts of the stored benchmark rows (frames/16 is at most 1 on the trained rungs and 1.875 at 30f)."""
    res = load(FILM_RESULTS)["settings"]
    uses = res["uses_record_or_n_frames"]
    consts, _ = module_consts(FROZEN_HEADS_PY)
    check(uses == load(FILM_GATE)["uses_record_or_n_frames"] == {t: list(v) for t, v in consts["USES_RECORD"].items()},
          "the benchmark results, its gate record and frozen_heads.USES_RECORD list the same frame-reading heads")
    trained = res["pools"]["trained_rungs"]
    check("v30" in res["views"] and "v30" not in trained, "30f is a benchmark view outside the trained rungs")
    seen = collections.defaultdict(set)          # view -> {(n_frames, first record feature)}
    for path in sorted(glob.glob(p(FILM_RUN_A))):
        for row in jsonl(os.path.relpath(path, R)):
            seen[row["view"]].add((row["record"]["n_frames"], row["r"][0]))
    check(set(seen) == set(res["views"]), "the stored benchmark rows cover every view")
    check(all(r == n / 16.0 for v in seen for n, r in seen[v]), "every stored row's first record feature is n_frames/16")
    top = max(n for v in trained for n, _ in seen[v])
    check(top == 16 and seen["v30"] == {(30, 1.875)},
          "the trained rungs reach 16 frames (frames/16 = 1); every 30f row reads 1.875")
    for s, t in STRUCT:
        for code, vid, term in BENCH_VAR:
            check(code in res["variants"][t], "the benchmark scored every listed variant")
            add("config.heads.reads_n_frames.%s.%s" % (s, vid), "yes" if code in uses[t] else "no",
                "%s %s reads the frame count (frames/16)" % (STRUCT_TERM[s], term), FILM_RESULTS,
                "settings.uses_record_or_n_frames.%s" % t,
                "'yes' when the stored list names the head; the list equals frozen_gate.json and the module constant "
                "film15_eval/frozen_heads.py USES_RECORD", "config", "§5.3",
                note="frames/16 is at most 1 on the trained rungs 0f-16f and 1.875 at 30f (stored benchmark rows), so "
                     "a 'yes' head extrapolates at 30f")


# ------------------------------------------------------------------------------------------------ splits (Table 1)

def token(t, ds, split, side=None):
    """Dataset token of make_tables.DS_NAME for an item of code type t."""
    if t in ("choice", "noul"):
        if ds == "nextqa":
            if split == "val" and side:
                return "nextqa_val70" if side == "train" else "nextqa_val30"
            return "nextqa_" + split
        return {"perception_test": "pt_test", "videocon": "videocon"}[ds]
    base = {"lsvq": "lsvq", "nextqa": "nextqa_counts", "perception_test": "pt_counts"}[ds]
    if ds == "nextqa" and split == "val" and side:
        return base + ("_val70" if side == "train" else "_val30")
    return base + "_" + split


TOKEN_TERM = {"nextqa_train": "NExT-QA train", "nextqa_val": "NExT-QA val", "nextqa_val70": "NExT-QA val, 70 % videos",
              "nextqa_val30": "NExT-QA val, 30 % videos", "nextqa_test": "NExT-QA test",
              "pt_test": "Perception Test (multiple choice)", "videocon": "VideoCon", "lsvq_train": "LSVQ train",
              "lsvq_val": "LSVQ val", "lsvq_test": "LSVQ test", "nextqa_counts_train": "NExT-QA counts train",
              "nextqa_counts_val": "NExT-QA counts val", "nextqa_counts_val70": "NExT-QA counts val, 70 % videos",
              "nextqa_counts_val30": "NExT-QA counts val, 30 % videos", "nextqa_counts_test": "NExT-QA counts test",
              "pt_counts_train": "Perception Test counts train", "pt_counts_val": "Perception Test counts val",
              "pt_counts_test": "Perception Test counts test"}
REGIME_TERM = {"fulltrain": "full-train frozen heads", "kllora": "KL-LoRA", "matched": "matched controls"}
PART_TERM = {"fit": "fit rows", "select": "checkpoint-selection panel", "rescale": "held-out validation rescaling rows",
             "test_id": "in-domain test", "test_ood": "out-of-domain test",
             "holdout": "held-out dataset, leave-one-dataset-out (Perception Test held out)",
             "holdout_fit": "fit rows of the leave-one-dataset-out heads",
             "holdout_rescale": "rescaling rows of the leave-one-dataset-out heads"}


def splits(pools):
    items = {}
    for f in sorted(glob.glob(p(ITEMS_GLOB))):
        for r in jsonl(vc.rel(f)):
            check(r["item_id"] not in items, "item ids are unique across the item files")
            items[r["item_id"]] = r
    side = load(SPLIT_E2)["videos"]
    parts = collections.defaultdict(dict)          # (regime, structure, part) -> {item_id: (dataset, video, token)}
    src = {}

    def put(regime, s, part, item_id, ds, video, tok, source):
        parts[(regime, s, part)][item_id] = (ds, video, tok)
        src.setdefault((regime, s, part), set()).add(source)

    code2s = {t: s for s, t in STRUCT}
    # full-train frozen heads: the item files (fit = train, rescale = val)
    part_of = {"train": "fit", "val": "rescale", "test": "test_id", "transfer": "test_ood"}
    for iid, r in items.items():
        s, t = code2s[r["type"]], r["type"]
        put("fulltrain", s, part_of[r["split"]], iid, r["dataset"], r["video_id"], token(t, r["dataset"], r["split"]),
            ITEMS_GLOB)
        if t == "score" and r["dataset"] == "perception_test" and r["split"] == "test":
            put("fulltrain", s, "holdout", iid, r["dataset"], r["video_id"], token(t, r["dataset"], r["split"]),
                ITEMS_GLOB)
        if t == "score" and r["dataset"] != "perception_test" and r["split"] in ("train", "val"):
            put("fulltrain", s, "holdout_" + part_of[r["split"]], iid, r["dataset"], r["video_id"],
                token(t, r["dataset"], r["split"]), ITEMS_GLOB)
    # KL-LoRA: the role files
    ood = {"choice": "perception_test", "noul": "videocon", "score": "perception_test"}
    role_part = {"train": "fit", "panel": "select", "step3": "rescale"}
    roles = {}
    for role, path in ROLES.items():
        roles[role] = jsonl(path)
        for r in roles[role]:
            it, t = r["item"], r["type"]
            s = code2s[t]
            sd = side.get(it["video_id"]) if (it["dataset"] == "nextqa" and it["split"] == "val") else None
            tok = token(t, it["dataset"], it["split"], sd)
            if role == "final":
                if r["part"] == "step3":
                    continue
                check(r["part"] == "test", "final rows are step-3 or test rows")
                part = "test_ood" if it["dataset"] == ood[t] else "test_id"
            else:
                part = role_part[role]
            put("kllora", s, part, r["item_id"], it["dataset"], it["video_id"], tok, path)
    # KL-LoRA final step-3 rows = the step-3 role
    fin_s3 = {r["item_id"] for r in roles["final"] if r["part"] == "step3"}
    check(fin_s3 == {r["item_id"] for r in roles["step3"]}, "KL-LoRA's final step-3 rows are the step-3 role items")
    # matched controls: the stored fit and rescaling keys
    ctrl = load(CTRL)
    for s, t in STRUCT:
        z = np.load(p(CTRL_NPZ % t), allow_pickle=False)
        for part, key in (("fit", "fit_key"), ("rescale", "step3_key")):
            for k in sorted({x.split("|")[0] for x in z[key].tolist()}):
                r = items[k]
                sd = side.get(r["video_id"]) if (r["dataset"] == "nextqa" and r["split"] == "val") else None
                put("matched", s, part, k, r["dataset"], r["video_id"], token(t, r["dataset"], r["split"], sd),
                    CTRL_NPZ % t)
        for part in ("test_id", "test_ood"):
            for iid, v in parts[("kllora", s, part)].items():
                put("matched", s, part, iid, v[0], v[1], v[2], CTRL)

    def videos(d):
        return len({(ds, v) for ds, v, _ in d.values()})

    # ---- checks against the counts the runs recorded
    full = {t: load(FULL[t]) for _, t in STRUCT}
    for s, t in STRUCT:
        fit = full[t]["types"][t]["fit"]
        check(10 * len(parts[("fulltrain", s, "fit")]) == fit["n_train_rows"], "%s full-train fit rows" % s)
        check(videos(parts[("fulltrain", s, "fit")]) == fit["n_train_videos"], "%s full-train fit videos" % s)
        check(10 * len(parts[("fulltrain", s, "rescale")]) == fit["n_val_rows"], "%s full-train rescaling rows" % s)
        for setname, sv in full[t]["types"][t]["sets"].items():
            if setname in ("test/all", "m2/film", "m2/testB"):
                continue
            ds = {"nextqa": "nextqa", "perception_test": "perception_test", "videocon": "videocon",
                  "lsvq": "lsvq"}[setname.split("/")[1]]
            sel = {k: v for part in ("test_id", "test_ood") for k, v in parts[("fulltrain", s, part)].items()
                   if v[0] == ds}
            check(14 * len(sel) == sv["n_rows"] and videos(sel) == sv["n_videos"],
                  "%s %s: 14 views x items and videos match the stored set" % (s, setname))
        cf = ctrl["types"][t]["control"]["fit"]
        for part, ni, nv in (("fit", "n_train_items", "n_train_videos"), ("rescale", "n_val_items", "n_val_videos")):
            d = parts[("matched", s, part)]
            check(len(d) == cf[ni] and videos(d) == cf[nv], "%s matched %s items and videos" % (s, part))
        for setname, sv in ctrl["types"][t]["control"]["sets"].items():
            if setname == "test/all":
                continue
            ds = setname.split("/")[1]
            sel = {k: v for part in ("test_id", "test_ood") for k, v in parts[("matched", s, part)].items()
                   if v[0] == ds}
            check(14 * len(sel) == sv["n_rows"] and videos(sel) == sv["n_videos"],
                  "%s matched %s: items and videos match the stored control set" % (s, setname))
        check(set(parts[("matched", s, "rescale")]) == set(parts[("kllora", s, "rescale")]),
              "%s: the matched controls and KL-LoRA rescale on the same items" % s)
        kv = {(ds, v) for ds, v, _ in parts[("kllora", s, "fit")].values()}
        mv = {(ds, v) for ds, v, _ in parts[("matched", s, "fit")].values()}
        check(kv == mv, "%s: the matched controls fit on KL-LoRA's fit videos" % s)
    check(set(parts[("matched", "score", "fit")]) == set(parts[("kllora", "score", "fit")]),
          "Score: the matched controls fit on exactly KL-LoRA's Score training items")
    man = load(MANIFEST_E2)["counts"]["roles"]
    for role, part in (("train", "fit"), ("panel", "select"), ("step3", "rescale")):
        for key, n in man[role]["items"].items():
            t, ds = key.split("/")
            got = sum(1 for v in parts[("kllora", code2s[t], part)].values() if v[0] == ds)
            check(got == n, "KL-LoRA %s %s: %d items as manifest_exp2.json records" % (role, key, n))
    check(pools == {"choice": len(parts[("kllora", "choice", "fit")]), "noul": len(parts[("kllora", "yesno", "fit")]),
                    "lsvq": sum(1 for v in parts[("kllora", "score", "fit")].values() if v[0] == "lsvq"),
                    "nextqa": sum(1 for v in parts[("kllora", "score", "fit")].values() if v[0] == "nextqa")},
          "KL-LoRA training pools as the training run recorded them")
    s3 = load(ADD)["S3"]
    lf, lr = parts[("fulltrain", "score", "holdout_fit")], parts[("fulltrain", "score", "holdout_rescale")]
    check(10 * len(lf) == s3["fit"]["n_train_rows"] and videos(lf) == s3["fit"]["n_train_videos"]
          and 10 * len(lr) == s3["fit"]["n_val_rows"] and s3["held_out"] == "perception_test",
          "leave-one-dataset-out fit and rescaling rows as the addendum recorded them")
    check(videos(parts[("fulltrain", "score", "holdout")]) == s3["sets"]["test/perception_test"]["n_videos"],
          "leave-one-dataset-out test videos")

    # ---- entries
    tree_tot = {("kllora", "choice", "fit"): "3,581", ("kllora", "yesno", "fit"): "7,162",
                ("kllora", "score", "fit"): "3,280", ("matched", "choice", "fit"): "410",
                ("matched", "yesno", "fit"): "820", ("matched", "score", "fit"): "3,280"}
    for (regime, s, part), d in sorted(parts.items()):
        if not d:
            continue                    # a part that only a check looked up (the full-train Score has no OOD set)
        sources = ", ".join(sorted(src[(regime, s, part)]))
        what = "%s, %s, %s" % (REGIME_TERM[regime], STRUCT_TERM[s], PART_TERM[part])
        by_tok = collections.defaultdict(dict)
        for iid, v in d.items():
            by_tok[v[2]][iid] = v
        for tok, dd in sorted(by_tok.items()):
            check(tok in TOKEN_TERM, "dataset token %s has a paper name" % tok)
            base = "split.%s.%s.%s.%s" % (regime, s, part, tok)
            add(base + ".videos", videos(dd), what + ": " + TOKEN_TERM[tok] + ", videos", sources,
                "items grouped by (dataset, video_id)", "distinct videos", "config", "Table 1")
            add(base + ".items", len(dd), what + ": " + TOKEN_TERM[tok] + ", items", sources, "item_id",
                "distinct items (one question or claim; each scored under every view)", "config", "Table 1")
        base = "split.%s.%s.%s" % (regime, s, part)
        add(base + ".videos", videos(d), what + ", videos (all datasets)", sources, "items grouped by (dataset, video_id)",
            "distinct (dataset, video) pairs over the part's datasets", "config", "Table 1")
        add(base + ".items", len(d), what + ", items (all datasets)", sources, "item_id",
            "distinct items over the part's datasets", "config", "Table 1", tree=tree_tot.get((regime, s, part)),
            note="The tree also prints this count in §6.2." if (regime, s, part) in tree_tot else "")
    # empty by design: the full-train Score heads have no out-of-domain test set
    add("split.fulltrain.score.test_ood.videos", 0, "full-train frozen heads, Score, out-of-domain test, videos",
        ITEMS_MANIFEST, "files", "none by design: all three Score datasets are in the full-train fit; the "
        "leave-one-dataset-out holdout is the out-of-domain case", "config", "Table 1")
    add("split.fulltrain.score.test_ood.items", 0, "full-train frozen heads, Score, out-of-domain test, items",
        ITEMS_MANIFEST, "files", "none by design (see the videos entry)", "config", "Table 1")
    sel_all = {}
    for s, _ in STRUCT:
        sel_all.update(parts[("kllora", s, "select")])
    add("split.kllora.all.select.items", len(sel_all), "KL-LoRA checkpoint-selection panel, items (all structures)",
        ROLES["panel"], "item_id", "items of role_panel_exp2.jsonl (each read on 3 views)", "config", "Table 1")

    # ---- KL-LoRA Score training labels; unseen data; video overlap with the test sets
    role_items = {r["item_id"]: r["item"] for r in roles["train"] if r["type"] == "score"}
    labels = collections.Counter(role_items[i]["label"] for i in parts[("kllora", "score", "fit")])
    cnt0 = sum(1 for i in parts[("kllora", "score", "fit")] if role_items[i]["dataset"] != "lsvq"
               and role_items[i]["source"]["count"] == 0)
    lsvq0 = sum(1 for i in parts[("kllora", "score", "fit")] if role_items[i]["dataset"] == "lsvq"
                and role_items[i]["label"] == 0)
    check(len(parts[("kllora", "score", "fit")]) == 3280, "3,280 KL-LoRA Score training items")
    add("split.kllora.score.fit.count0_items", cnt0, "KL-LoRA Score training items whose true count is 0",
        ROLES["train"], "item.source.count (count items)", "count items (NExT-QA counts) with source count 0",
        "config", "Table 1", n=sum(1 for i in role_items.values() if i["dataset"] != "lsvq"),
        note="The tree (§5.1) states zero count-0 Score labels in training.")
    add("split.kllora.score.fit.lsvq_level0_items", lsvq0, "KL-LoRA Score training items at LSVQ quality level 0",
        ROLES["train"], "item.label (LSVQ)", "LSVQ level 0 is a quality level, not a count; reported separately",
        "config", "Table 1")
    add("split.kllora.score.fit.label_distribution", ", ".join("%d: %s" % (k, "{:,}".format(labels.get(k, 0)))
                                                              for k in range(5)),
        "KL-LoRA Score training labels (levels 0-4, LSVQ and NExT-QA counts together)", ROLES["train"], "item.label",
        "label counts over the 3,280 Score training items", "config", "Table 1")
    seen = sum(1 for role in ("train", "panel", "step3") for r in roles[role]
               if r["item"]["dataset"] in ("perception_test", "videocon"))
    add("split.kllora.pt_videocon_items_seen", seen, "Perception Test and VideoCon items among KL-LoRA's training, "
        "selection and rescaling rows", ", ".join(ROLES[r] for r in ("train", "panel", "step3")), "item.dataset",
        "count of rows whose dataset is perception_test or videocon", "config", "Table 1",
        note="The tree (§5.1) states Perception Test and VideoCon are strictly unseen.")
    for regime, used in (("fulltrain", ("fit", "rescale")), ("kllora", ("fit", "select", "rescale")),
                         ("matched", ("fit", "rescale"))):
        u = {(v[0], v[1]) for s, _ in STRUCT for part in used for v in parts[(regime, s, part)].values()}
        te = {(v[0], v[1]) for s, _ in STRUCT for part in ("test_id", "test_ood")
              for v in parts[(regime, s, part)].values()}
        add("split.%s.test_video_overlap" % regime, len(u & te), "videos shared by the %s training/selection/"
            "rescaling rows and any test set" % REGIME_TERM[regime], "see the split entries", "(dataset, video_id)",
            "intersection of the (dataset, video) sets of %s and of the test parts" % "/".join(used), "config",
            "Table 1")
    return parts


def main():
    t0 = time.time()
    full = {t: load(FULL[t]) for _, t in STRUCT}
    hp = params_section(full)
    heads_config(full, hp)
    pools = lora_config()
    prereg()
    verdict()
    frame_feature()
    splits(pools)
    out = os.path.join(vc.OUT, "config_numbers.json")
    vc.write_entries(out, ENTRIES)
    print("checks passed: %d distinct (%d evaluations)" % (len(CHECKS), sum(CHECKS.values())))
    for c, n in CHECKS.items():
        print("  ok  %s%s" % (c, "" if n == 1 else "  (x%d)" % n))
    print("wrote %s (%d entries) in %.1f s" % (vc.rel(out), len(ENTRIES), time.time() - t0))
    for e in sorted(ENTRIES, key=lambda e: e["id"]):
        if e["tree_value"] is not None or e["id"].startswith(("config.prereg", "config.kllora.verdict")):
            print("  %-48s %-40s tree %s" % (e["id"], str(e["value"])[:40], e["tree_value"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
