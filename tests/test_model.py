"""check the minimal transformer against hf gpt2 and against a plain torch hook.

uses a tiny random gpt2 so nothing is downloaded.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from interp_lens.model import Config, Transformer, gpt2_hf_to_tl


@pytest.fixture(scope="module")
def pair():
    torch.manual_seed(0)
    hcfg = transformers.GPT2Config(
        n_layer=3, n_head=4, n_embd=32, n_positions=64, vocab_size=101,
        activation_function="gelu_new", resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
    )
    hf = transformers.GPT2LMHeadModel(hcfg).eval()
    # random init leaves biases and ln at defaults; perturb so they matter
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "bias" in n or "ln" in n:
                p.add_(0.1 * torch.randn_like(p))
    cfg = Config(n_layers=3, d_model=32, n_heads=4, d_head=8, d_mlp=128, d_vocab=101, n_ctx=64)
    ours = Transformer(cfg, gpt2_hf_to_tl(hf.state_dict(), n_heads=4))
    tokens = torch.randint(0, 101, (2, 9))
    return hf, ours, tokens


def test_clean_logits_match_hf(pair):
    hf, ours, tokens = pair
    ref = hf(tokens).logits
    got, _ = ours(tokens)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def _hf_with_head_zeroed(hf, tokens, layer, head, d_head):
    """reference: zero one head's slice of the input to attn.c_proj with a torch hook."""

    def pre_hook(_mod, args):
        (x,) = args
        x = x.clone()
        x[..., head * d_head:(head + 1) * d_head] = 0
        return (x,)

    h = hf.transformer.h[layer].attn.c_proj.register_forward_pre_hook(pre_hook)
    try:
        return hf(tokens).logits
    finally:
        h.remove()


@pytest.mark.parametrize("layer,head", [(0, 0), (1, 2), (2, 3)])
def test_zero_head_matches_torch_hook(pair, layer, head):
    hf, ours, tokens = pair
    ref = _hf_with_head_zeroed(hf, tokens, layer, head, d_head=8)
    scale = torch.ones(1, 3, 4)
    scale[0, layer, head] = 0
    got, _ = ours(tokens, head_scale=scale)
    clean, _ = ours(tokens)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    assert (got - clean).abs().max() > 1e-3  # ablation actually changed something


def test_zero_mlp_matches_torch_hook(pair):
    hf, ours, tokens = pair
    h = hf.transformer.h[1].mlp.register_forward_hook(lambda m, a, out: out * 0)
    try:
        ref = hf(tokens).logits
    finally:
        h.remove()
    ms = torch.ones(1, 3)
    ms[0, 1] = 0
    got, _ = ours(tokens, mlp_scale=ms)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_batched_scales_equal_single_runs(pair):
    _, ours, tokens = pair
    t = tokens[:1].expand(3, -1)
    scale = torch.ones(3, 3, 4)
    scale[1, 0, 1] = 0
    scale[2, 2, 2] = 0.5
    batched, _ = ours(t, head_scale=scale)
    for i in range(3):
        single, _ = ours(tokens[:1], head_scale=scale[i:i + 1])
        torch.testing.assert_close(batched[i:i + 1], single, atol=1e-5, rtol=1e-5)


def test_patterns_are_causal_and_normalised(pair):
    _, ours, tokens = pair
    _, cache = ours(tokens, keep_patterns=True)
    p = cache["pattern"][1]
    assert p.shape == (2, 4, 9, 9)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 4, 9))
    assert torch.all(p.triu(1) == 0)


def test_patch_self_is_noop_and_head_patch_matches_hf_hook(pair):
    hf, ours, tokens = pair
    a, b = tokens[:1], tokens[1:]
    la, ca = ours(a, keep_acts=True)
    _, cb = ours(b, keep_acts=True)
    L, H, dh = 3, 4, 8
    z_a, m_a = torch.stack(ca["z"], 1), torch.stack(ca["mlp"], 1)
    same, _ = ours(a, patch={"z_src": z_a, "z_mask": torch.ones(1, L, H, dtype=torch.bool),
                             "mlp_src": m_a, "mlp_mask": torch.ones(1, L, dtype=torch.bool)})
    torch.testing.assert_close(same, la, atol=1e-5, rtol=1e-5)

    # patch head 2.1 with its z from run b; reference: hf hook that writes b's slice
    z_b = torch.stack(cb["z"], 1)
    mask = torch.zeros(1, L, H, dtype=torch.bool)
    mask[0, 2, 1] = True
    got, _ = ours(a, patch={"z_src": z_b, "z_mask": mask})
    src = z_b[0, 2, 1]  # [t, dh]

    def pre_hook(_mod, args):
        (x,) = args
        x = x.clone()
        x[0, :, 1 * dh:2 * dh] = src
        return (x,)

    hk = hf.transformer.h[2].attn.c_proj.register_forward_pre_hook(pre_hook)
    try:
        ref = hf(a).logits
    finally:
        hk.remove()
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    assert (got - la).abs().max() > 1e-4
