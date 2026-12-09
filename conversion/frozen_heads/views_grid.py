"""Frame views of an item's 16-frame grid (SPEC §3), their view record and the head input r.

Grid views, every item and every split (positions in the 16-frame base sequence; loss weight):
    full_d   0-15            1.0        left_d   0-7             0.5        right_d  8-15            0.5
    full_m   0,2,...,14      1.0        left_m   0,2,4,6         0.5        right_m  8,10,12,14      0.5
    full_s   0,4,8,12        1.0        left_s   0,4             0.5        right_s  8,12            0.5
    none     no frames       1.0
Test-only views, splits test and transfer, after the grid views:
    win4_0, win4_1  vlm2vcdm.views.view_positions("win4", vlm2vcdm.views.view_seed(seed_id, "win4", d)), d = 0, 1;
                    seed_id = item["source"].get("claim_id") or item["item_id"] (SPEC_ERRATA E2: NExT-QA test Noul
                    items carry their Milestone 2 claim id there, so the windows are Milestone 2's; such an item
                    without it is refused rather than given different windows).
    rand_a, rand_b  x = SHA-256 of "vcdm1|<item_id>|<view>" as a 256-bit big-endian integer; size = (4, 6, 8, 10,
                    12)[x mod 5], x //= 5; then, from pool = [0..15], size draws without replacement: n = len(pool),
                    take pool.pop(x mod n), x //= n; the drawn positions sorted. No random generator is involved.
    SPEC §3 gives no loss weight for the test-only views (they are never trained on): their weight is None.
View record: vlm2vcdm.views.view_record(positions, meta); r = vlm2vcdm.route2.record_vector(record) as floats.
"""
import hashlib
import os
import sys

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PKG_DIR)          # holds vlm2vcdm/ (Milestone 2 code, imported, never edited)
if PROJECT_DIR not in sys.path:
    sys.path.append(PROJECT_DIR)
from vlm2vcdm import route2  # noqa: E402
from vlm2vcdm import views as m2views  # noqa: E402

GRID = 16
GRID_VIEWS = (("full_d", tuple(range(16)), 1.0), ("full_m", tuple(range(0, 16, 2)), 1.0),
              ("full_s", (0, 4, 8, 12), 1.0), ("left_d", tuple(range(8)), 0.5), ("left_m", (0, 2, 4, 6), 0.5),
              ("left_s", (0, 4), 0.5), ("right_d", tuple(range(8, 16)), 0.5), ("right_m", (8, 10, 12, 14), 0.5),
              ("right_s", (8, 12), 0.5), ("none", (), 1.0))
TEST_SPLITS = ("test", "transfer")
TEST_VIEWS = ("win4_0", "win4_1", "rand_a", "rand_b")
ALL_VIEWS = tuple(v for v, _, _ in GRID_VIEWS) + TEST_VIEWS
RAND_SIZES = (4, 6, 8, 10, 12)


def seed_id(item):
    """The id that seeds the win4 views (SPEC §3, SPEC_ERRATA E2)."""
    claim = (item.get("source") or {}).get("claim_id")
    if claim is not None and (not isinstance(claim, str) or not claim.strip()):
        raise ValueError("%s: source.claim_id must be a non-empty string, got %r" % (item["item_id"], claim))
    if not claim and item["dataset"] == "nextqa" and item["type"] == "noul" and item["split"] == "test":
        raise ValueError("%s: a NExT-QA test Noul item needs its Milestone 2 claim id in source.claim_id "
                         "(SPEC_ERRATA E2); without it its win4 windows would not be Milestone 2's" % item["item_id"])
    return claim or item["item_id"]


def win4_positions(sid, draw):
    return m2views.view_positions("win4", m2views.view_seed(sid, "win4", draw))


def rand_positions(item_id, view):
    x = int.from_bytes(hashlib.sha256(("vcdm1|%s|%s" % (item_id, view)).encode("utf-8")).digest(), "big")
    size = RAND_SIZES[x % len(RAND_SIZES)]
    x //= len(RAND_SIZES)
    pool, drawn = list(range(GRID)), []
    for _ in range(size):
        n = len(pool)
        drawn.append(pool.pop(x % n))
        x //= n
    return sorted(drawn)


def item_views(item):
    """[{"view", "positions", "weight"}] of an item (keys item_id, split, dataset, type, source), in plan order."""
    out = [{"view": v, "positions": list(p), "weight": w} for v, p, w in GRID_VIEWS]
    if item["split"] in TEST_SPLITS:
        sid = seed_id(item)
        for d in (0, 1):
            out.append({"view": "win4_%d" % d, "positions": win4_positions(sid, d), "weight": None})
        for v in ("rand_a", "rand_b"):
            out.append({"view": v, "positions": rand_positions(item["item_id"], v), "weight": None})
    return out


def view_record(positions, meta):
    """(view record, r as a list of 4 floats) for the frames shown; meta is the frame cache's JSON."""
    rec = m2views.view_record(positions, meta)
    return rec, [float(x) for x in route2.record_vector(rec)]
