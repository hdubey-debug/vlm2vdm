"""KL-LoRA training curve (SPEC_PHASE1_VERIFY.md §4): out/lora_numbers.json (section "S2") and
out/figdata/lora_curve.json.

Source: vcdm_lora/runs/train_20261130/validations.jsonl (one line per validation) and train_done.json. What the
stored fields are (vcdm_lora/train_exp2.py, module docstring, read only):
  metric       the panel metric: mean over the three structures of the structure's view-weighted mean log loss
               (-log p(label), p clipped at 1e-12) on the validation panel (data/role_panel_exp2.jsonl: each item x its
               3 views, 2,145 rows), LoRA on; Score is the mean over its two datasets (LSVQ, NExT-QA counts).
               Checked here: metric = mean of per_type.<t>.weighted_log_loss, Score's = mean of its by_dataset.
  caption_nll  mean per-token NLL (teacher-forced, current model) of the 100 greedy captions stored at row 0 (LoRA
               off, 16-frame full view, "Describe the video in detail.").
  drift        caption_nll minus caption_nll at row 0 (signed; checked here).
  row          training rows (item-views) seen; 8 rows per optimizer step. Ids say "row", never "step": the step of
               row 2,500 is 312 and "step 3..." is a banned string.
Selection (train_exp2.select, imported read only): the lowest panel metric among validations with drift <= 0.10,
earliest on ties. Anchors: the selected row is 17,500 (= train_done.json and config.lora.selected_row), its drift
equals config.lora.selected.drift exactly, the limit train_exp2.DRIFT_MAX equals config.lora.drift_limit, and the
validation lines equal train_done.json's history.
Status: the curve values are outcomes of the training run's fixed validation protocol (measured, as
config.lora.selected.drift); the peak drift is a summary chosen now (post hoc); the selected row is a configuration
fact (config, as config.lora.selected_row); the rule was fixed in EXPECTATIONS_EXP2_20261130.md §2 (pre-registered).
  srun --partition=compute --exclude='compute[005-007]' -c 8 --mem=32G -t 90 \
       env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B paper/verify/lora_numbers.py
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vn_common as vc  # noqa: E402
import phase1_common as pc  # noqa: E402

sys.path.insert(0, os.path.join(vc.ROOT, "vcdm_lora"))
import train_exp2 as te  # noqa: E402   (read only: select, DRIFT_MAX)

SCRIPT = "paper/verify/lora_numbers.py"
NUMBERS = "lora_numbers.json"
RUN = os.path.join(vc.ROOT, "vcdm_lora", "runs", "train_20261130")
VALS = os.path.join(RUN, "validations.jsonl")
DONE = os.path.join(RUN, "train_done.json")
SECTION = "S2"


def row_id(row, metric):
    return "train.lora.row%05d.%s" % (row, metric)


def peak_drift(history):
    """(row, drift) of the largest drift; the earliest row on ties."""
    best = max(history, key=lambda h: (h["drift"], -h["row"]))
    return best["row"], best["drift"]


def main():
    pc.log("lora_numbers: start")
    with open(VALS) as f:
        vals = [json.loads(x) for x in f if x.strip()]
    done = pc.read_json(DONE)
    held = pc.other_numbers((NUMBERS,))
    rows = [v["row"] for v in vals]
    pc.require(len(vals) == 10 and rows == sorted(rows) and rows[0] == 0 and done["stop_reason"] == "completed",
               "validations: %d lines, rows %s, stop %s" % (len(vals), rows, done.get("stop_reason")))
    hist = done["history"]
    pc.require([(h["row"], h["metric"], h["drift"]) for h in hist] == [(v["row"], v["metric"], v["drift"])
                                                                         for v in vals],
               "validations.jsonl and train_done.json history disagree")
    nll0 = vals[0]["caption_nll"]
    for v in vals:
        pt = v["per_type"]
        sc_ = pt["score"]
        pc.require(abs(sc_["weighted_log_loss"] - (sc_["by_dataset"]["lsvq"] + sc_["by_dataset"]["nextqa"]) / 2) <= 1e-12,
                   "row %d: Score panel log loss is not the mean of its two datasets" % v["row"])
        m = (pt["noul"]["weighted_log_loss"] + pt["choice"]["weighted_log_loss"] + sc_["weighted_log_loss"]) / 3
        pc.require(abs(m - v["metric"]) <= 1e-12, "row %d: metric %r is not the mean of the three structures %r" % (
            v["row"], v["metric"], m))
        pc.require(abs((v["caption_nll"] - nll0) - v["drift"]) <= 1e-12,
                   "row %d: drift %r is not caption_nll - caption_nll(row 0)" % (v["row"], v["drift"]))
    sel = te.select(hist)
    sel_drift = held["config.lora.selected.drift"][1]["value"]
    pc.require(sel["row"] == 17500 == done["selected"]["row"] == held["config.lora.selected_row"][1]["value"] and
               sel["drift"] == sel_drift == done["selected"]["drift"],
               "selected row %s drift %r vs train_done %s / config %r" % (sel["row"], sel["drift"],
                                                                         done["selected"]["row"], sel_drift))
    pc.require(te.DRIFT_MAX == held["config.lora.drift_limit"][1]["value"] == 0.1,
               "drift limit %r vs config.lora.drift_limit %r" % (te.DRIFT_MAX,
                                                                 held["config.lora.drift_limit"][1]["value"]))
    pc.log("anchors: metric = mean of the three structures' panel log losses on all 10 rows; drift = caption_nll - "
           "caption_nll(row 0); selected row %d, drift %r = config.lora.selected.drift; limit %r = "
           "config.lora.drift_limit" % (sel["row"], sel["drift"], te.DRIFT_MAX))

    src = "%s; %s" % (vc.rel(VALS), vc.rel(DONE))
    E = []
    for v in vals:
        r = v["row"]
        common = "validation after %s training rows (%s of 2,625 optimizer updates)" % ("{:,}".format(r),
                                                                                        "{:,}".format(v["opt_step"]))
        E.append(vc.entry(row_id(r, "panel_log_loss"), v["metric"],
                          "KL-LoRA training, validation panel log loss after %s training rows" % "{:,}".format(r),
                          vc.rel(VALS), "row %d: metric" % r, "mean over Yes/No, Choice and Score of the view-weighted "
                          "mean log loss on the validation panel (2,145 item-views); Score = mean of LSVQ and NExT-QA "
                          "counts (train_exp2.py docstring; checked: equals the mean of per_type.weighted_log_loss)",
                          "measured", SECTION, SCRIPT, note=common))
        E.append(vc.entry(row_id(r, "caption_nll"), v["caption_nll"],
                          "KL-LoRA training, caption NLL (nats per token) after %s training rows" % "{:,}".format(r),
                          vc.rel(VALS), "row %d: caption_nll" % r, "mean per-token NLL, teacher-forced with the "
                          "current model, of the 100 greedy captions generated with LoRA off at row 0", "measured",
                          SECTION, SCRIPT, note=common))
        E.append(vc.entry(row_id(r, "drift"), v["drift"],
                          "KL-LoRA training, caption drift (nats per token) after %s training rows" % "{:,}".format(r),
                          vc.rel(VALS), "row %d: drift" % r, "caption NLL at this row minus caption NLL at row 0 "
                          "(signed; checked against caption_nll)", "measured", SECTION, SCRIPT, note=common))
    prow, pdrift = peak_drift(vals)
    E.append(vc.entry("train.lora.peak.drift", pdrift, "KL-LoRA training, largest caption drift over the 10 "
                      "validations (nats per token)", vc.rel(VALS), "max over lines of drift",
                      "maximum of the stored drift over the 10 validations", "post hoc", SECTION, SCRIPT,
                      note="at row %d; limit %r" % (prow, te.DRIFT_MAX)))
    E.append(vc.entry("train.lora.peak.row", prow, "KL-LoRA training, training rows at the largest caption drift",
                      vc.rel(VALS), "row of the max drift", "row of the maximum stored drift (earliest on ties)",
                      "post hoc", SECTION, SCRIPT))
    E.append(vc.entry("train.lora.selected.row", sel["row"], "KL-LoRA training, selected checkpoint (training rows)",
                      src, "train_done.json selected.row; train_exp2.select(history)",
                      "train_exp2.select over the stored history (lowest panel metric among validations with drift "
                      "<= 0.10, earliest on ties); equals train_done.json and config.lora.selected_row", "config",
                      SECTION, SCRIPT, note="panel log loss %r, drift %r" % (sel["metric"], sel["drift"])))
    E.append(vc.entry("train.lora.selected.rule", done["rule"], "KL-LoRA training, checkpoint selection rule", src,
                      "train_done.json rule", "stored string; the rule of EXPECTATIONS_EXP2_20261130.md §2 (best panel "
                      "metric among validations with drift <= 0.10), ties to the earliest as train_exp2.select",
                      "pre-registered", SECTION, SCRIPT))
    # only VN-backed scalars go to the figure data (per-structure losses and optimizer updates stay out: the x axis is
    # training rows, and every plotted scalar must be a VN entry)
    curve = {"definition": "KL-LoRA validations: training rows seen, panel log loss (the selection metric), caption "
                           "NLL and caption drift (NLL minus NLL at row 0, nats per token); each value is the VN entry "
                           "named next to it",
             "source": src, "drift_limit": te.DRIFT_MAX, "selected_row": sel["row"],
             "selection_rule": done["rule"], "peak_drift_row": prow,
             "rows": [{"row": v["row"], "panel_log_loss": v["metric"],
                       "caption_nll": v["caption_nll"], "drift": v["drift"],
                       "id_panel_log_loss": row_id(v["row"], "panel_log_loss"), "id_drift": row_id(v["row"], "drift"),
                       "id_caption_nll": row_id(v["row"], "caption_nll")} for v in vals]}
    for w in pc.write_all(NUMBERS, E, figdata=[("lora_curve.json", curve)]):
        pc.log("wrote %s" % vc.rel(w))
    pc.log("lora_numbers: %d entries" % len(E))


if __name__ == "__main__":
    pc.run_main(main)
