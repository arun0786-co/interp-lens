"""tracr-style loading, the split forward used by eap, eap itself and the scoring helpers.

no downloads: models are tiny and random.
"""

import pytest
import torch

from interp_lens.circuits import (
    ablation_scores, candidate_edges, eap_scores, largest_gap_cut, node_names, rank_report, tracr_metric,
)
from interp_lens.engine import Engine
from interp_lens.loaders import Loaded, _hook_to_node, edges_to_node_edges, edges_to_nodes, interpbench_model, tracr_tokenizer
from interp_lens.model import Config, Transformer

from conftest import random_state


def tracr_like(norm: str, causal: bool, n_out: int = 3, seed: int = 0) -> Transformer:
    cfg = Config(n_layers=2, d_model=12, n_heads=3, d_head=4, d_mlp=24, d_vocab=7, n_ctx=6,
                 act_fn="gelu", normalization=norm, causal=causal)
    sd = random_state(cfg, seed)
    sd["unembed.W_U"] = sd["unembed.W_U"][:, :n_out]
    sd["unembed.b_U"] = sd["unembed.b_U"][:n_out]
    return Transformer(cfg, sd)


@pytest.fixture(params=[("none", False), ("none", True), ("LN", True)])
def model(request):
    return tracr_like(*request.param)


def tokens(b=5, t=6, seed=0):
    return torch.randint(1, 7, (b, t), generator=torch.Generator().manual_seed(seed))


def test_interpbench_cfg_none_norm_and_bidirectional():
    raw = {"n_layers": 2, "d_model": 12, "n_heads": 3, "d_head": 4, "d_mlp": 24, "d_vocab": 7, "n_ctx": 6,
           "act_fn": "gelu", "normalization_type": None, "attention_dir": "bidirectional", "attn_only": False}
    cfg = Config(n_layers=2, d_model=12, n_heads=3, d_head=4, d_mlp=24, d_vocab=7, n_ctx=6)
    sd = random_state(cfg)
    sd["unembed.W_U"] = sd["unembed.W_U"][:, :1]
    del sd["unembed.b_U"]
    sd["blocks.0.attn.mask"] = torch.ones(6, 6)
    m = interpbench_model(raw, sd)
    assert m.cfg.normalization == "none" and not m.cfg.causal
    logits, cache = m(tokens(), keep_patterns=True)
    assert logits.shape == (5, 6, 1)
    # bidirectional: position 0 attends to later positions
    assert float(cache["pattern"][0][:, :, 0, 1:].sum()) > 0
    causal = interpbench_model(dict(raw, attention_dir="causal"), sd)
    _, c2 = causal(tokens(), keep_patterns=True)
    assert float(c2["pattern"][0][:, :, 0, 1:].abs().sum()) == 0


def test_none_norm_is_identity():
    m = tracr_like("none", True)
    x = torch.randn(2, 3, 12)
    assert torch.equal(m._ln(x, "blocks.0.ln1"), x)


def test_split_zero_matches_forward(model):
    x = tokens()
    ref, _ = model(x)
    c = model.cfg
    b, t = x.shape
    sp = {"q": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model), "k": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model),
          "v": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model), "mlp": torch.zeros(b, c.n_layers, t, c.d_model),
          "out": torch.zeros(b, t, c.d_model)}
    got, cache = model.run(x, split=sp)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    # per-head results plus b_O add up to the attention output of the layer
    assert cache["result"][0].shape == (b, c.n_heads, t, c.d_model)


def _metric(model):
    targets = torch.randint(0, 3, (5, 6), generator=torch.Generator().manual_seed(1))
    return tracr_metric(targets, categorical=True)


def test_eap_edge_score_is_first_order_patch_effect(model):
    """raw eap score of u -> v equals d/d eps of the metric when eps * delta_u is added to v's input."""
    clean, corrupt = tokens(seed=0), tokens(seed=1)
    metric = _metric(model)
    r = eap_scores(model, clean, corrupt, metric)
    c = model.cfg
    b, t = clean.shape

    def zeros():
        return {"q": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model, dtype=torch.float64),
                "k": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model, dtype=torch.float64),
                "v": torch.zeros(b, c.n_layers, c.n_heads, t, c.d_model, dtype=torch.float64),
                "mlp": torch.zeros(b, c.n_layers, t, c.d_model, dtype=torch.float64),
                "out": torch.zeros(b, t, c.d_model, dtype=torch.float64)}

    m64 = Transformer(c, {k: v.double() for k, v in model.w.items()})
    m64.w = {k: v.double() for k, v in model.w.items()}
    with torch.no_grad():
        _, cc = m64.run(corrupt, split=zeros())
        _, cl = m64.run(clean, split=zeros())
    out_u = lambda cache: cache["result"][0][:, 1]  # u = a0.1
    delta = out_u(cc) - out_u(cl)
    base = float(metric(m64.run(clean, split=zeros())[0]))
    eps = 1e-6
    for v, key, idx, j in [("m0", "mlp", (slice(None), 0), 0), ("a1.2", "k", (slice(None), 1, 2), 1), ("out", "out", (slice(None),), 0)]:
        sp = zeros()
        sp[key][idx] = eps * delta
        fd = (float(metric(m64.run(clean, split=sp)[0])) - base) / eps
        assert r["edges_raw"][("a0.1", v)][j] == pytest.approx(fd, rel=1e-3, abs=1e-5)


def test_eap_node_score_matches_output_gradient():
    """node score = delta_u . d metric / d out_u, checked by finite differences on m0's output."""
    model = tracr_like("LN", True)
    clean, corrupt = tokens(seed=0), tokens(seed=1)
    metric = _metric(model)
    r = eap_scores(model, clean, corrupt, metric)
    with torch.no_grad():
        _, cc = model(corrupt, keep_acts=True)
        _, cl = model(clean, keep_acts=True)
    c = model.cfg
    src = torch.stack(cl["mlp"], 1).clone()
    eps = 1e-3
    src[:, 0] += eps * (cc["mlp"][0] - cl["mlp"][0])
    mm = torch.zeros(clean.shape[0], c.n_layers, dtype=torch.bool)
    mm[:, 0] = True
    zm = torch.zeros(clean.shape[0], c.n_layers, c.n_heads, dtype=torch.bool)
    z = torch.stack(cl["z"], 1)
    patched = metric(model(clean, patch={"z_src": z, "z_mask": zm, "mlp_src": src, "mlp_mask": mm})[0])
    fd = (float(patched) - r["metric_clean"]) / eps
    assert r["nodes"]["m0"] == pytest.approx(fd, rel=2e-2, abs=1e-4)


def test_ablation_scores_zero_and_resample():
    model = tracr_like("none", False)
    clean = tokens(seed=0)
    metric = _metric(model)
    r = ablation_scores(model, clean, clean, metric)
    # resampling from the same input changes nothing
    assert max(abs(x) for x in r["resample"]) < 1e-5
    i = r["names"].index("a1.2")
    hs = torch.ones(1, 2, 3)
    hs[0, 1, 2] = 0
    assert r["zero"][i] == pytest.approx(float(metric(model(clean, hs)[0])) - r["base"], abs=1e-6)


def test_candidate_edges():
    cfg = Config(n_layers=2, d_model=4, n_heads=2, d_head=2, d_mlp=8, d_vocab=5)
    e = candidate_edges(cfg)
    assert ("embed", "out") in e and ("a0.0", "m0") in e and ("m0", "a1.1") in e
    assert ("a0.0", "a0.1") not in e and ("m1", "a1.0") not in e and ("a1.0", "m0") not in e
    assert len(node_names(cfg)) == 6


def test_hook_mapping_tracr_edges():
    # verbatim from InterpBench case 3 edges.pkl
    edges = [('blocks.1.attn.hook_result[2]', 'blocks.1.hook_resid_post'), ('blocks.0.hook_mlp_out', 'blocks.1.hook_q_input[2]'),
             ('blocks.0.hook_mlp_out', 'blocks.1.hook_k_input[2]'), ('hook_embed', 'blocks.0.hook_mlp_in'),
             ('hook_pos_embed', 'blocks.1.hook_q_input[2]'), ('blocks.1.hook_q_input[2]', 'blocks.1.attn.hook_q[2]')]
    assert set(edges_to_nodes(edges)) == {"a1.2", "m0"}
    assert set(edges_to_node_edges(edges)) == {("a1.2", "out"), ("m0", "a1.2"), ("embed", "m0"), ("embed", "a1.2")}
    assert _hook_to_node("blocks.2.attn.hook_z[1]") == "a2.1"
    assert _hook_to_node("blocks.0.mlp.hook_post") == "m0"


def test_largest_gap_and_report():
    s = {"a": 10.0, "b": -9.0, "c": 1.0, "d": 0.5, "e": 0.0}
    assert set(largest_gap_cut(s)) == {"a", "b"}
    r = rank_report(s, ["a", "c"])
    assert r["known_k"]["precision"] == 0.5
    assert r["hidden_k_gap"]["f1"] == pytest.approx(0.5)
    assert r["truth_ranks"] == {"a": 1, "c": 3}


def test_tracr_vocab_engine():
    enc = {"BOS": 0, "PAD": 1, "a": 2, "b": 3, "(": 4, ")": 5, "x": 6}
    tok = tracr_tokenizer(enc)
    model = tracr_like("none", True)
    loaded = Loaded("tracr-test", model, tok, prepend_bos=True, bos_id=0, out_vocab=["lo", "mid", "hi"])
    e = Engine(loaded)
    assert e.encode("a ( x )") == [0, 2, 4, 6, 5]
    assert e.token_id("mid") == 1
    r = e.run("a ( x )", "hi", "lo")
    assert {x["token"] for x in r["top"]} <= {"lo", "mid", "hi"}
    m = e.macro("a ( x )", "hi", "lo")
    assert len(m["heads"]) == 2 and len(m["mlps"]) == 2
