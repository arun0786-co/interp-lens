import pytest
import torch

PROMPT = "when mary and john went to the store , john gave a drink to"
Q = dict(prompt=PROMPT, answer="mary", foil="john")


def test_macro_matches_single_runs(tiny_engine):
    e = tiny_engine
    m = e.macro(**Q)
    base = e.run(**Q)["metric"]
    assert m["base"] == pytest.approx(base, abs=1e-5)
    for l in range(e.cfg.n_layers):
        for h in range(e.cfg.n_heads):
            r = e.run(**Q, interventions=[{"kind": "head", "layer": l, "head": h, "scale": 0}])
            assert m["heads"][l][h] == pytest.approx(r["metric"] - base, abs=1e-4)
        r = e.run(**Q, interventions=[{"kind": "mlp", "layer": l, "scale": 0}])
        assert m["mlps"][l] == pytest.approx(r["metric"] - base, abs=1e-4)


def test_macro_on_top_of_pins(tiny_engine):
    e = tiny_engine
    pin = [{"kind": "head", "layer": 0, "head": 1, "scale": 0}]
    m = e.macro(**Q, interventions=pin)
    assert m["base"] == pytest.approx(e.run(**Q, interventions=pin)["metric"], abs=1e-5)
    assert m["heads"][0][1] == pytest.approx(0.0, abs=1e-5)  # already ablated


def test_head_after_equals_run(tiny_engine):
    e = tiny_engine
    r = e.head(layer=1, head=2, scale=0.5, **Q)
    ref = e.run(**Q, interventions=[{"kind": "head", "layer": 1, "head": 2, "scale": 0.5}])
    assert r["after"]["metric"] == pytest.approx(ref["metric"], abs=1e-5)
    assert r["before"]["metric"] == pytest.approx(e.run(**Q)["metric"], abs=1e-5)
    T = len(r["tokens"])
    assert len(r["pattern"]) == T and all(len(row) == T for row in r["pattern"])


def test_zero_head_equals_manual_removal(tiny_engine):
    """zero-ablating head h equals subtracting its z @ W_O term from the residual by hand."""
    e = tiny_engine
    w, c = e.model.w, e.cfg
    ids = torch.tensor([e.encode(PROMPT)])
    _, cache = e.model(ids, keep_patterns=True)
    # one-layer-deep check: ablate a head in the last layer, recompute only the tail by hand
    l, h = c.n_layers - 1, 1
    x = w["embed.W_E"][ids] + w["pos_embed.W_pos"][: ids.shape[1]]
    hs = torch.ones(1, c.n_layers, c.n_heads)
    full, _ = e.model(ids, hs)
    hs[0, l, h] = 0
    abl, _ = e.model(ids, hs)
    # the change must come only through head (l, h): recompute that head's output directly
    resid = x
    for ll in range(l):
        resid = _block(e, resid, ll)
    hn = e.model._ln(resid, f"blocks.{l}.ln1")
    v = torch.einsum("btd,de->bte", hn, w[f"blocks.{l}.attn.W_V"][h]) + w[f"blocks.{l}.attn.b_V"][h]
    head_out = (cache["pattern"][l][0, h] @ v[0]) @ w[f"blocks.{l}.attn.W_O"][h]
    attn_full = _attn(e, hn, l)
    resid_full = resid + attn_full
    resid_abl = resid + attn_full - head_out
    def tail(r):
        r = r + _mlp(e, r, l)
        return e.model._ln(r, "ln_final") @ w["unembed.W_U"] + w["unembed.b_U"]
    torch.testing.assert_close(tail(resid_full), full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(tail(resid_abl), abl, atol=1e-4, rtol=1e-4)


def _attn(e, hn, l):
    w, c = e.model.w, e.cfg
    p = f"blocks.{l}.attn"
    out = w[f"{p}.b_O"].clone().expand(hn.shape[0], hn.shape[1], -1).clone()
    T = hn.shape[1]
    for h in range(c.n_heads):
        q = hn @ w[f"{p}.W_Q"][h] + w[f"{p}.b_Q"][h]
        k = hn @ w[f"{p}.W_K"][h] + w[f"{p}.b_K"][h]
        v = hn @ w[f"{p}.W_V"][h] + w[f"{p}.b_V"][h]
        s = (q @ k.transpose(-1, -2)) / c.d_head ** 0.5
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        out = out + (s.softmax(-1) @ v) @ w[f"{p}.W_O"][h]
    return out


def _mlp(e, r, l):
    w = e.model.w
    hn = e.model._ln(r, f"blocks.{l}.ln2")
    a = torch.nn.functional.gelu(hn @ w[f"blocks.{l}.mlp.W_in"] + w[f"blocks.{l}.mlp.b_in"], approximate="tanh")
    return a @ w[f"blocks.{l}.mlp.W_out"] + w[f"blocks.{l}.mlp.b_out"]


def _block(e, r, l):
    r = r + _attn(e, e.model._ln(r, f"blocks.{l}.ln1"), l)
    return r + _mlp(e, r, l)


def test_bad_interventions_raise(tiny_engine):
    with pytest.raises(ValueError):
        tiny_engine.run(**Q, interventions=[{"kind": "head", "layer": 9, "head": 0, "scale": 0}])
    with pytest.raises(ValueError):
        tiny_engine.run(**Q, interventions=[{"kind": "head", "layer": 0, "head": 7, "scale": 0}])
