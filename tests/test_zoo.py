"""Tests of vlm2vdm.zoo and vlm2vdm.metrics. They never touch the network.

Tests that need the release files read them from the folder named by the VLM2VDM_ZOO_DIR environment variable (the six
v0.1.0 files, e.g. the folder download_zoo wrote) and are skipped, with that reason, when it is unset. Tests that need
torch are skipped when torch is not installed.
"""
import json
import os
import pathlib
import shutil

import numpy as np
import pytest

from vlm2vdm import metrics, zoo

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
POOL = ("16f", "8f", "4f", "0f")                      # the paper's pooled 0f-16f rows (30f excluded)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
TARSIER2_DIMS = (3584, 512, 18944)                    # Tarsier2-7B language model: hidden, k/v width, MLP width
N_LAYERS = 28


@pytest.fixture(scope="module")
def zoo_dir():
    d = os.environ.get("VLM2VDM_ZOO_DIR")
    if not d:
        pytest.skip("VLM2VDM_ZOO_DIR is not set (a folder holding the six v0.1.0 release files)")
    missing = [n for n in zoo.ASSETS if not (pathlib.Path(d) / n).is_file()]
    if missing:
        pytest.skip("release files missing from VLM2VDM_ZOO_DIR: %s" % ", ".join(missing))
    return pathlib.Path(d)


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the tests must not touch the network")
    monkeypatch.setattr(zoo.urllib.request, "urlretrieve", refuse)


def _tarsier_names(n_layers):
    """Adapter tensor names for every target projection of n_layers Tarsier2 decoder layers."""
    out = set()
    for i in range(n_layers):
        for t in TARGETS:
            block = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            out |= {"%d.%s.%s.lora_A" % (i, block, t), "%d.%s.%s.lora_B" % (i, block, t)}
    return out


# ---------------------------------------------------------------- metrics (no release files needed)

def test_metrics_follow_the_paper_definitions():
    p = np.array([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8], [0.0, 1.0]])
    y = np.array([1, 1, 1, 0])
    assert metrics.decisions(p).tolist() == [1, 0, 1, 1]          # a tie goes to the later candidate
    assert metrics.accuracy(p, y) == 0.5
    assert np.isclose(metrics.log_loss(p, y), np.mean(-np.log([0.5, 0.1, 0.8, 1e-12])))   # p(label) = 0 -> 1e-12
    # top-label confidences .5, .9, .8, 1.0 fall in equal-width bins 5, 9, 8, 9 (1.0 joins the last bin):
    # bin 5 +(1 - .5), bin 8 +(1 - .8), bin 9 (0 - .9) + (0 - 1.0)
    assert np.isclose(metrics.ece(p, y), (0.5 + 0.2 + 1.9) / 4)


# ---------------------------------------------------------------- download and verify

def test_asset_table_matches_the_release_files(zoo_dir):
    for name, info in zoo.ASSETS.items():
        assert (zoo_dir / name).stat().st_size == info["size"], name
        assert zoo.sha256_file(zoo_dir / name) == info["sha256"], name
    sums = zoo_dir / "SHA256SUMS.txt"
    if sums.is_file():
        listed = dict(reversed(line.split()) for line in sums.read_text().splitlines() if line.strip())
        assert listed == {n: i["sha256"] for n, i in zoo.ASSETS.items()}


def test_download_copies_verifies_and_keeps_good_files(zoo_dir, tmp_path, no_network):
    out = zoo.download_zoo(dest=tmp_path / "zoo", local_dir=zoo_dir)
    assert sorted(p.name for p in out.iterdir()) == sorted(zoo.ASSETS)
    # every file is present and verified now, so a second call fetches nothing (urlretrieve would raise)
    assert zoo.download_zoo(dest=out) == out


def test_sha256_rejects_a_corrupted_file(zoo_dir, tmp_path, no_network):
    name = "frozen_params.json"
    bad = tmp_path / "bad"
    bad.mkdir()
    data = bytearray((zoo_dir / name).read_bytes())
    data[100] ^= 0x01                                               # one flipped bit, same size
    (bad / name).write_bytes(bytes(data))
    dest = tmp_path / "zoo"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        zoo.download_zoo(dest=dest, files=[name], local_dir=bad)
    assert not (dest / name).exists() and not (dest / (name + ".part")).exists()
    # a corrupted copy already in place is replaced by a verified one
    shutil.copyfile(str(bad / name), str(dest / name))
    zoo.download_zoo(dest=dest, files=[name], local_dir=zoo_dir)
    assert zoo.sha256_file(dest / name) == zoo.ASSETS[name]["sha256"]


# ---------------------------------------------------------------- release predictions

@pytest.mark.parametrize("structure", zoo.STRUCTURES)
def test_load_preds_gives_every_method_at_every_budget(zoo_dir, structure):
    p = zoo.load_preds(structure, zoo_dir)
    n = len(p)
    assert set(p.probs) == set(zoo.METHODS) | {"Matched State-Head"}
    assert set(p.frames.tolist()) == set(zoo.FRAMES)
    _, counts = np.unique(p.item_id, return_counts=True)
    assert (counts == len(zoo.FRAMES)).all()                       # every item at all five budgets
    assert p.key.tolist() == ["%s|%s" % (i, f) for i, f in zip(p.item_id.tolist(), p.frames.tolist())]
    for a in (p.clip_id, p.label, p.n_cand, p.scope, p.hit, p.evidence_span, p.fps):
        assert len(a) == n
    assert ((p.label >= 0) & (p.label < p.n_cand)).all()
    K = p.probs["Direct"].shape[1]
    inside = np.arange(K)[None, :] < p.n_cand[:, None]
    for m, a in p.probs.items():
        assert a.shape == (n, K), m
        assert not np.isnan(a).any(), m
        assert np.allclose(a.sum(axis=1), 1.0, atol=1e-9), m
        assert (a[~inside] == 0).all(), m                          # no mass past a row's candidates
    pv = p.post_hoc["per-view temp"]
    assert np.isnan(pv[p.frames == "30f"]).all() and not np.isnan(pv[p.frames != "30f"]).any()
    assert ("per-level" in p.post_hoc) == (structure == "score")


def test_release_predictions_reproduce_paper_table3(zoo_dir):
    """Pooled 0f-16f log loss (and one ECE and accuracy) on the 500-clip benchmark: paper Table 3, within 5e-4."""
    want = json.loads((FIXTURES / "paper_table3.json").read_text())["values"]
    fn = {"log_loss_pool_0f_16f": metrics.log_loss, "ece_pool_0f_16f": metrics.ece,
          "accuracy_pool_0f_16f": metrics.accuracy}
    checked = []
    for group, by_structure in want.items():
        for structure, by_method in by_structure.items():
            p = zoo.load_preds(structure, zoo_dir)
            pool = np.isin(p.frames, POOL)
            assert pool.sum() == len(p) * 4 // 5
            for method, value in by_method.items():
                got = fn[group](p.probs[method][pool], p.label[pool])
                assert abs(got - value) < 5e-4, (group, structure, method, got, value)
                checked.append((group, structure, method))
    assert ("log_loss_pool_0f_16f", "choice", "View-Head") in checked
    assert ("log_loss_pool_0f_16f", "choice", "State-Head") in checked
    assert ("log_loss_pool_0f_16f", "choice", "KL-LoRA") in checked
    assert ("log_loss_pool_0f_16f", "yesno", "1-Temp") in checked
    assert ("log_loss_pool_0f_16f", "choice", "Direct") in checked


# ---------------------------------------------------------------- frozen heads

@pytest.mark.parametrize("structure", zoo.STRUCTURES)
def test_frozen_heads_reproduce_released_rows(zoo_dir, structure):
    """Real benchmark rows (readout log-scores and view records stored in a fixture): the frozen 1-Temp, per-view
    temperature and View-Head give the released probabilities."""
    heads = zoo.load_frozen_heads(zoo_dir)
    p = zoo.load_preds(structure, zoo_dir)
    rows = json.loads((FIXTURES / "heads_rows.json").read_text())[structure]
    pos = {k: i for i, k in enumerate(p.key.tolist())}
    idx = np.array([pos[r["key"]] for r in rows])
    logits = np.full((len(rows), p.probs["Direct"].shape[1]), -np.inf)
    for i, r in enumerate(rows):
        logits[i, :len(r["logits"])] = r["logits"]
    frames = np.array([r["frames"] for r in rows])
    assert set(frames.tolist()) == set(zoo.FRAMES)
    record = np.array([r["record"] for r in rows])
    n_frames = np.array([r["n_frames"] for r in rows])
    for method in ("Direct", "1-Temp", "View-Head"):
        got = heads.apply(structure, method, logits, frames=frames, n_frames=n_frames, record=record)
        np.testing.assert_allclose(got, p.probs[method][idx], rtol=0, atol=1e-12, err_msg=method)
    got = heads.apply(structure, "per-view temp", logits, frames=frames)
    np.testing.assert_allclose(got, p.post_hoc["per-view temp"][idx], rtol=0, atol=1e-12)
    # the View-Head uses the view record: a different record changes the probabilities
    other = heads.apply(structure, "View-Head", logits, frames=frames, n_frames=n_frames, record=record[::-1])
    assert not np.allclose(other, p.probs["View-Head"][idx])


@pytest.mark.parametrize("structure", zoo.STRUCTURES)
def test_temperatures_from_released_direct_probabilities(zoo_dir, structure):
    """1-Temp and the per-view temperature applied to the released Direct probabilities give the released ones."""
    heads = zoo.load_frozen_heads(zoo_dir)
    p = zoo.load_preds(structure, zoo_dir)
    with np.errstate(divide="ignore"):
        logp = np.log(p.probs["Direct"])                            # 0 past n_cand -> -inf, ignored
    got = heads.apply(structure, "1-Temp", logp, n_cand=p.n_cand)
    np.testing.assert_allclose(got, p.probs["1-Temp"], rtol=0, atol=1e-12)
    assert not np.allclose(got, p.probs["Direct"])
    got = heads.apply(structure, "per-view temp", logp, n_cand=p.n_cand, frames=p.frames)
    np.testing.assert_allclose(got, p.post_hoc["per-view temp"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("structure", zoo.STRUCTURES)
def test_state_heads_use_the_hidden_state(zoo_dir, structure):
    heads = zoo.load_frozen_heads(zoo_dir)
    rows = json.loads((FIXTURES / "heads_rows.json").read_text())[structure]
    K = max(len(r["logits"]) for r in rows)
    logits = np.full((len(rows), K), -np.inf)
    for i, r in enumerate(rows):
        logits[i, :len(r["logits"])] = r["logits"]
    frames = np.array([r["frames"] for r in rows])
    with pytest.raises(ValueError, match="hidden"):
        heads.apply(structure, "State-Head", logits, frames=frames)
    rng = np.random.default_rng(0)
    for method in ("State-Head", "Matched State-Head"):
        sm = heads.maps[structure][method]
        h = sm["pca_mean"] + rng.standard_normal((2, len(rows), sm["pca_mean"].shape[0]))
        p0 = heads.apply(structure, method, logits, frames=frames, hidden=h[0])
        p1 = heads.apply(structure, method, logits, frames=frames, hidden=h[1])
        n_cand = np.array([len(r["logits"]) for r in rows])
        assert np.allclose(p0.sum(axis=1), 1.0) and (p0[np.arange(K)[None, :] >= n_cand[:, None]] == 0).all()
        assert not np.allclose(p0, p1)


# ---------------------------------------------------------------- KL-LoRA adapter

def test_adapter_file_holds_every_target_of_the_28_layers(zoo_dir):
    hdr = zoo.read_safetensors_header(zoo_dir / zoo.ADAPTER_FILE)
    meta = hdr.pop("__metadata__")
    assert meta["base_model"] == "omni-research/Tarsier2-7b-0115"
    assert meta["checkpoint"] == "KL-LoRA training row 17,500"
    assert meta["module_root"] == "language_model.model.layers"
    assert set(meta["target_modules"].split(",")) == set(TARGETS)
    r = int(meta["rank"])
    assert set(hdr) == _tarsier_names(N_LAYERS)
    for k, v in hdr.items():
        assert v["dtype"] == "BF16", k
        assert (v["shape"][0] if k.endswith("lora_A") else v["shape"][1]) == r, k


def _mock_tarsier(torch, n_layers, dims, device="cpu"):
    """A model with Tarsier2's module names: language_model.model.layers[i].{self_attn,mlp}.<proj>, an lm_head, and a
    decoy q_proj in the vision tower (outside the adapter root)."""
    nn = torch.nn
    hid, kv, inter = dims

    def lin(i, o, bias):
        return nn.Linear(i, o, bias=bias, device=device)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj = lin(hid, hid, True), lin(hid, kv, True), lin(hid, kv, True)
            self.o_proj = lin(hid, hid, False)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = lin(hid, inter, False), lin(hid, inter, False), \
                lin(inter, hid, False)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = Attn(), MLP()

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer() for _ in range(n_layers)])

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.lm_head = Decoder(), lin(hid, 11, False)

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    class Top(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model, self.vision_tower = LM(), Vision()

    return Top()


def _wrapped(model):
    root = model.language_model.model.layers
    return {n for n, m in root.named_modules() if type(m).__name__ == "LoRALinear"}


def test_apply_kllora_attaches_and_loads_exactly_the_file(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)
    dims, r = (8, 4, 12), 16
    model = _mock_tarsier(torch, N_LAYERS, dims)
    root = model.language_model.model.layers
    tensors = {}
    for name, m in root.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS:
            tensors[name + ".lora_A"] = torch.randn(r, m.in_features).to(torch.bfloat16)
            tensors[name + ".lora_B"] = torch.randn(m.out_features, r).to(torch.bfloat16)
    meta = {"rank": "16", "alpha": "32", "dropout": "0.05", "target_modules": ",".join(sorted(TARGETS)),
            "module_root": "language_model.model.layers"}
    path = tmp_path / "adapter.safetensors"
    st.save_file(tensors, str(path), metadata=meta)
    assert set(tensors) == _tarsier_names(N_LAYERS)
    x = torch.randn(3, dims[0])
    ref_q = model.language_model.model.layers[5].self_attn.q_proj
    base_out = ref_q(x)
    zoo.apply_kllora(model, path)
    wrapped = _wrapped(model)
    assert {n + "." + k for n in wrapped for k in ("lora_A", "lora_B")} == set(tensors)
    assert type(model.vision_tower.attn.q_proj) is torch.nn.Linear              # outside the root: untouched
    assert type(model.language_model.lm_head) is torch.nn.Linear
    for n, m in root.named_modules():
        if n in wrapped:
            assert m.lora_A.dtype == torch.float32 and m.lora_A.requires_grad
            assert torch.equal(m.lora_A.data, tensors[n + ".lora_A"].float())
            assert torch.equal(m.lora_B.data, tensors[n + ".lora_B"].float())
            assert not m.base.weight.requires_grad
    q = model.language_model.model.layers[5].self_attn.q_proj
    assert q.base is ref_q
    A = tensors["5.self_attn.q_proj.lora_A"].float()
    B = tensors["5.self_attn.q_proj.lora_B"].float()
    with torch.no_grad():
        assert torch.allclose(q(x), base_out + 2.0 * (x @ A.T @ B.T), atol=1e-5)  # scale = alpha / rank = 2
    # a model whose projections do not match the file is refused
    with pytest.raises(ValueError, match="do not match"):
        zoo.apply_kllora(_mock_tarsier(torch, N_LAYERS - 1, dims), path)


def test_apply_kllora_fits_the_release_adapter_to_tarsier2_shapes(zoo_dir):
    """The release adapter attaches to a Tarsier2-7B-shaped model (meta device: names and shapes, no weights) with no
    missing and no unexpected tensor."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    path = zoo_dir / zoo.ADAPTER_FILE
    model = _mock_tarsier(torch, N_LAYERS, TARSIER2_DIMS, device="meta")
    zoo.apply_kllora(model, path)
    have = set(zoo.read_safetensors_header(path)) - {"__metadata__"}
    assert {n + "." + k for n in _wrapped(model) for k in ("lora_A", "lora_B")} == have
