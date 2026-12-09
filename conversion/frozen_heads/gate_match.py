"""Gate G-match (SPEC §9): Noul full_d on fresh NExT-QA claims against the stored Milestone 2 s (CPU only).

  python3 gate_match.py --run runs/<run> --items_files data/items_noul_nextqa_test.jsonl [--expect 100]
          [--tol 0.375] [--m2_run ../vlm2vcdm/results/nextqa_fresh_literal_20261120]
          [--m2_claims ../vlm2vcdm/data/claims_nextqa_fresh.jsonl]

Every Noul full_d row of the run is joined to the Milestone 2 row '<claim id>|full16|0' of the stored fresh run (claim
id = the item's source.claim_id, SPEC_ERRATA E2), after checking that the item's video, question, proposed text and
label are the Milestone 2 claim's. PASS: the run has exactly --expect such rows, every row joins, every
|s_new - s_stored| <= --tol (whole bf16 logit steps), and both runs ran on g nodes (H100 PCIe; the stored run ran on
g002). Exit 0 PASS, 1 FAIL. A relative path starts at this folder.
Also reported, not gated (SPEC §9 gates on s): the largest |h_new - h_stored| per layer (21, 28) at the answer position
over the joined claims, against the Milestone 2 run's stored states of the same full16 rows.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

import run_typed

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
M2_DIR = os.path.join(os.path.dirname(PKG_DIR), "vlm2vcdm")
M2_RUN = os.path.join(M2_DIR, "results", "nextqa_fresh_literal_20261120")
M2_CLAIMS = os.path.join(M2_DIR, "data", "claims_nextqa_fresh.jsonl")
G_NODE = re.compile(r"^g\d+$")


def _lines(path):
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:                  # a torn last line
                continue


def m2_full16_s(m2_run):
    """{claim_id: s} of the stored rows of view full16, draw 0."""
    out = {}
    for path in sorted(glob.glob(os.path.join(m2_run, "*.jsonl"))):
        for r in _lines(path):
            if r.get("view") == "full16" and r.get("draw") == 0:
                out[r["claim_id"]] = float(r["s"])
    return out


def m2_hosts(m2_run):
    out = []
    for path in sorted(glob.glob(os.path.join(m2_run, "*_runinfo.json"))):
        with open(path) as f:
            info = json.load(f)
        out.append([info.get("host"), info.get("gpu")])
    return out


def run_rows(run_dir):
    """Noul full_d rows of every shard of the run, and the [host, gpu] of every launch."""
    rows, hosts = [], []
    for index_path in sorted(glob.glob(os.path.join(run_dir, "*_index.json"))):
        stem = index_path[:-len("_index.json")]
        if os.path.exists(stem + ".jsonl"):
            rows += [dict(r, _h=stem + "_h.npy") for r in _lines(stem + ".jsonl")
                     if r.get("type") == "noul" and r.get("view") == "full_d"]
        if os.path.exists(stem + "_runinfo.json"):
            with open(stem + "_runinfo.json") as f:
                hosts += [[ln.get("host"), ln.get("gpu")] for ln in json.load(f).get("launches", [])]
    return rows, hosts


def m2_states(m2_run):
    """{claim_id: float32 [2, hidden]}: the stored layer-21 and layer-28 states of the full16 rows."""
    out = {}
    for index_path in sorted(glob.glob(os.path.join(m2_run, "*_index.json"))):
        stem = index_path[:-len("_index.json")]
        if not os.path.exists(stem + "_h.npy"):
            continue
        with open(index_path) as f:
            index = json.load(f)
        keep = [index["hidden_layers"].index(k) for k in (21, 28)]
        h = np.load(stem + "_h.npy", mmap_mode="r")
        for r, (cid, view, draw) in enumerate(index["rows"]):
            if view == "full16" and draw == 0:
                out[cid] = np.asarray(h[r][keep], dtype=np.float32)
    return out


def state_report(pairs, m2):
    """'layer 21 max |dh| .., layer 28 max |dh| ..' over (row, claim id) pairs, or why it could not be computed."""
    worst, stores = np.zeros(2), {}
    for r, cid in pairs:
        if cid not in m2 or not os.path.exists(r["_h"]):
            return "state check skipped: no stored state for %s or no %s" % (cid, r["_h"])
        h = stores.setdefault(r["_h"], np.load(r["_h"], mmap_mode="r"))
        worst = np.maximum(worst, np.abs(np.asarray(h[r["h_row"]], dtype=np.float32) - m2[cid]).max(axis=1))
    return "state check (reported, not gated): layer 21 max |dh| %.4f, layer 28 max |dh| %.4f over %d claims" % (
        worst[0], worst[1], len(pairs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--run", required=True)
    ap.add_argument("--items_files", nargs="+", required=True)
    ap.add_argument("--expect", type=int, default=100)
    ap.add_argument("--tol", type=float, default=0.375)
    ap.add_argument("--m2_run", default=M2_RUN)
    ap.add_argument("--m2_claims", default=M2_CLAIMS)
    args = ap.parse_args(argv)
    res = run_typed.resolve
    items = {it["item_id"]: it for _, its in run_typed.load_items([res(p) for p in args.items_files]) for it in its}
    m2_s = m2_full16_s(res(args.m2_run))
    m2_claims = {c["claim_id"]: c for c in _lines(res(args.m2_claims))}
    rows, hosts = run_rows(res(args.run))
    problems, joined, pairs = [], [], []
    if len(rows) != args.expect:
        problems.append("%d Noul full_d rows in the run, expected %d" % (len(rows), args.expect))
    for r in rows:
        it = items.get(r["item_id"])
        cid = None if it is None else (it.get("source") or {}).get("claim_id")
        if it is None or cid not in m2_s or cid not in m2_claims:
            problems.append("%s: no item, or no Milestone 2 claim and full16 row for claim id %r" % (r["item_id"], cid))
            continue
        c = m2_claims[cid]
        if [str(c["video_id"]), c["question"], c["proposed"], c["label"]] != \
                [it["video_id"], it["question"], it["proposed"], it["label"]]:
            problems.append("%s: video, question, proposed text or label differ from Milestone 2 claim %s" % (
                r["item_id"], cid))
            continue
        joined.append((abs(float(r["s"]) - m2_s[cid]), r["item_id"], cid, float(r["s"]), m2_s[cid]))
        pairs.append((r, cid))
    all_hosts = [["run"] + h for h in hosts] + [["milestone2"] + h for h in m2_hosts(res(args.m2_run))]
    off = [h for h in all_hosts if not (isinstance(h[1], str) and G_NODE.match(h[1]))]
    if not hosts or off:
        problems.append("not every launch ran on a g node (H100 PCIe): %s" % (off or "no launch recorded in the run"))
    over = [j for j in joined if j[0] > args.tol]
    joined.sort(reverse=True)
    print("G-match: %d Noul full_d rows, %d joined to Milestone 2 full16 rows; hosts %s" % (
        len(rows), len(joined), all_hosts))
    if joined:
        print("max |ds| %.3f, mean |ds| %.4f, exactly equal %d; %d of %d claims beyond the tolerance %.3f" % (
            joined[0][0], sum(j[0] for j in joined) / len(joined), sum(j[0] == 0 for j in joined), len(over),
            len(joined), args.tol))
        for d, iid, cid, s_new, s_old in joined[:5]:
            print("  |ds| %.4f  %s (%s): s_new %.4f, s_stored %.4f" % (d, iid, cid, s_new, s_old))
        print(state_report(pairs, m2_states(res(args.m2_run))))
    for p in problems[:20]:
        print("PROBLEM " + p)
    ok = not problems and not over and bool(joined)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
