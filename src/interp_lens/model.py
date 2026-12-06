"""minimal gpt-2 style transformer with per-head and per-mlp intervention scales.

weights use transformerlens names and shapes (W_Q is [heads, d_model, d_head], ...),
so the same code runs openai gpt-2 small (converted from hf safetensors) and
interpbench models (saved as transformerlens state dicts).

an intervention is a scale on a component's contribution to the residual stream:
  head_scale[b, layer, head] multiplies that head's z before W_O (0 = zero ablation)
  mlp_scale[b, layer] multiplies the mlp output (0 = zero ablation)
b is the batch index, so many ablations can run in one batched forward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F


@dataclass
class Config:
    n_layers: int
    d_model: int
    n_heads: int
    d_head: int
    d_mlp: int
    d_vocab: int
    n_ctx: int = 1024
    act_fn: str = "gelu_new"
    normalization: str = "LN"  # "LN" (with weights), "LNPre" (no weights, folded) or "none"
    eps: float = 1e-5
    causal: bool = True  # False for the bidirectional tracr cases

    def to_dict(self) -> dict:
        return asdict(self)


def _act(x: torch.Tensor, name: str) -> torch.Tensor:
    if name in ("gelu_new", "gelu_pytorch_tanh"):
        return F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu(x)
    if name == "relu":
        return F.relu(x)
    raise ValueError(f"unknown act_fn {name}")


class Transformer(torch.nn.Module):
    def __init__(self, cfg: Config, state: dict[str, torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        self.w = {k: v.detach().float() for k, v in state.items()}
        self._check()

    def _check(self) -> None:
        c = self.cfg
        assert self.w["embed.W_E"].shape == (c.d_vocab, c.d_model)
        assert self.w["blocks.0.attn.W_Q"].shape == (c.n_heads, c.d_model, c.d_head)
        assert self.w["blocks.0.attn.W_O"].shape == (c.n_heads, c.d_head, c.d_model)
        assert self.w["blocks.0.mlp.W_in"].shape == (c.d_model, c.d_mlp)

    def _ln(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        if self.cfg.normalization == "none":
            return x
        x = x - x.mean(-1, keepdim=True)
        x = x / (x.pow(2).mean(-1, keepdim=True) + self.cfg.eps).sqrt()
        if self.cfg.normalization == "LN":
            x = x * self.w[f"{prefix}.w"] + self.w[f"{prefix}.b"]
        return x

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, dict]:
        return self.run(tokens, *args, **kwargs)

    def run(
        self,
        tokens: torch.Tensor,
        head_scale: torch.Tensor | None = None,
        mlp_scale: torch.Tensor | None = None,
        keep_patterns: bool = False,
        last_only: bool = False,
        patch: dict | None = None,
        keep_acts: bool = False,
        split: dict | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """tokens [b, t] -> logits [b, t, vocab] ([b, vocab] if last_only), cache.

        cache["pattern"][layer] is [b, heads, t_q, t_k] when keep_patterns is set.
        cache["z"][layer] is [b, heads, t, d_head] and cache["mlp"][layer] is
        [b, t, d_model] when keep_acts is set.

        patch replaces activations with ones from another run (activation patching,
        resample ablation). keys: "z_src" [b, L, H, t, d_head] with "z_mask" [b, L, H]
        (bool), and "mlp_src" [b, L, t, d_model] with "mlp_mask" [b, L]. where the
        mask is set the source activation is used; scales are applied after.

        split gives every node its own copy of its input so gradients can be taken per
        node (edge attribution patching). keys: "q", "k", "v" [b, L, H, t, d_model],
        "mlp" [b, L, t, d_model], "out" [b, t, d_model]; each is added to the residual
        stream that node reads (before its layer norm). zeros leave the output unchanged.
        with split set, cache["embed"] [b, t, d_model], cache["result"][layer]
        [b, H, t, d_model] (per-head output, without b_O) and cache["mlp"] are kept.
        forward() is no_grad; call run() directly under autograd.
        """
        c, w = self.cfg, self.w
        b, t = tokens.shape
        if head_scale is None:
            head_scale = torch.ones(b, c.n_layers, c.n_heads)
        if mlp_scale is None:
            mlp_scale = torch.ones(b, c.n_layers)
        head_scale = head_scale.expand(b, -1, -1).float()
        mlp_scale = mlp_scale.expand(b, -1).float()

        x = w["embed.W_E"][tokens] + w["pos_embed.W_pos"][:t]
        if c.causal:
            mask = torch.ones(t, t, dtype=torch.bool).tril()
        else:
            mask = torch.ones(t, t, dtype=torch.bool)
        cache: dict = {"pattern": [], "z": [], "mlp": [], "result": []}
        if split is not None:
            cache["embed"] = x
        patch = patch or {}
        for l in range(c.n_layers):
            p = f"blocks.{l}"
            if split is None:
                h = self._ln(x, f"{p}.ln1")
                hq = hk = hv = h
                eq = "btd,hde->bhte"
            else:
                hq, hk, hv = (self._ln(x[:, None] + split[n][:, l], f"{p}.ln1") for n in "qkv")
                eq = "bhtd,hde->bhte"
            q = torch.einsum(eq, hq, w[f"{p}.attn.W_Q"]) + w[f"{p}.attn.b_Q"][None, :, None]
            k = torch.einsum(eq, hk, w[f"{p}.attn.W_K"]) + w[f"{p}.attn.b_K"][None, :, None]
            v = torch.einsum(eq, hv, w[f"{p}.attn.W_V"]) + w[f"{p}.attn.b_V"][None, :, None]
            scores = q @ k.transpose(-1, -2) / math.sqrt(c.d_head)
            scores = scores.masked_fill(~mask, float("-inf"))
            pattern = scores.softmax(-1)
            if keep_patterns:
                cache["pattern"].append(pattern)
            z = pattern @ v  # [b, h, t, d_head]
            if "z_mask" in patch:
                zm = patch["z_mask"][:, l, :, None, None]
                z = torch.where(zm, patch["z_src"][:, l], z)
            if keep_acts:
                cache["z"].append(z)
            z = z * head_scale[:, l, :, None, None]
            if split is None:
                attn_out = torch.einsum("bhte,hed->btd", z, w[f"{p}.attn.W_O"]) + w[f"{p}.attn.b_O"]
            else:
                result = torch.einsum("bhte,hed->bhtd", z, w[f"{p}.attn.W_O"])
                cache["result"].append(result)
                attn_out = result.sum(1) + w[f"{p}.attn.b_O"]
            x = x + attn_out

            h = self._ln(x if split is None else x + split["mlp"][:, l], f"{p}.ln2")
            m = _act(h @ w[f"{p}.mlp.W_in"] + w[f"{p}.mlp.b_in"], c.act_fn)
            m = m @ w[f"{p}.mlp.W_out"] + w[f"{p}.mlp.b_out"]
            if "mlp_mask" in patch:
                m = torch.where(patch["mlp_mask"][:, l, None, None], patch["mlp_src"][:, l], m)
            if keep_acts or split is not None:
                cache["mlp"].append(m)
            x = x + m * mlp_scale[:, l, None, None]

        if split is not None:
            x = x + split["out"]
        if last_only:
            x = x[:, -1]
        x = self._ln(x, "ln_final")
        logits = x @ w["unembed.W_U"] + w["unembed.b_U"]
        return logits, cache


def gpt2_hf_to_tl(sd: dict[str, torch.Tensor], n_heads: int) -> dict[str, torch.Tensor]:
    """convert hf gpt2 weights (Conv1D layout) to transformerlens names and shapes.

    follows the mapping in transformer_lens/pretrained/weight_conversions/gpt2.py.
    """
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
    d_model = sd["wte.weight"].shape[1]
    d_head = d_model // n_heads
    n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("h."))
    out = {
        "embed.W_E": sd["wte.weight"],
        "pos_embed.W_pos": sd["wpe.weight"],
        "ln_final.w": sd["ln_f.weight"],
        "ln_final.b": sd["ln_f.bias"],
        "unembed.W_U": sd["wte.weight"].T.contiguous(),
        "unembed.b_U": torch.zeros(sd["wte.weight"].shape[0]),
    }
    for l in range(n_layers):
        p, o = f"h.{l}", f"blocks.{l}"
        out[f"{o}.ln1.w"] = sd[f"{p}.ln_1.weight"]
        out[f"{o}.ln1.b"] = sd[f"{p}.ln_1.bias"]
        out[f"{o}.ln2.w"] = sd[f"{p}.ln_2.weight"]
        out[f"{o}.ln2.b"] = sd[f"{p}.ln_2.bias"]
        W = sd[f"{p}.attn.c_attn.weight"]  # [d_model, 3*d_model]
        bq = sd[f"{p}.attn.c_attn.bias"]
        for name, Wi, bi in zip("QKV", W.split(d_model, dim=1), bq.split(d_model)):
            out[f"{o}.attn.W_{name}"] = Wi.reshape(d_model, n_heads, d_head).permute(1, 0, 2).contiguous()
            out[f"{o}.attn.b_{name}"] = bi.reshape(n_heads, d_head)
        out[f"{o}.attn.W_O"] = sd[f"{p}.attn.c_proj.weight"].reshape(n_heads, d_head, d_model)
        out[f"{o}.attn.b_O"] = sd[f"{p}.attn.c_proj.bias"]
        out[f"{o}.mlp.W_in"] = sd[f"{p}.mlp.c_fc.weight"]
        out[f"{o}.mlp.b_in"] = sd[f"{p}.mlp.c_fc.bias"]
        out[f"{o}.mlp.W_out"] = sd[f"{p}.mlp.c_proj.weight"]
        out[f"{o}.mlp.b_out"] = sd[f"{p}.mlp.c_proj.bias"]
    return out
