"""load gpt-2 small and interpbench models into the minimal transformer.

all downloads go under data/ (gitignored). sizes at the time of writing:
  openai-community/gpt2 model.safetensors 548 MB, tokenizer.json 1.3 MB
  cybershiptrooper/InterpBench ioi/ll_model.pth 42 MB, tracr-style cases ~30 KB each
"""

from __future__ import annotations

import io
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .model import Config, Transformer, gpt2_hf_to_tl

DATA = Path(__file__).resolve().parents[2] / "data"
GPT2_REPO = "openai-community/gpt2"
INTERPBENCH_REPO = "cybershiptrooper/InterpBench"


@dataclass
class Loaded:
    name: str
    model: Transformer
    tokenizer: Tokenizer
    prepend_bos: bool = True
    fixed_len: int | None = None  # left-pad inputs with eos to this length
    ground_truth: dict = field(default_factory=dict)  # {"edges": [...], "nodes": [...]}
    meta: dict = field(default_factory=dict)


def _fetch(repo: str, filename: str, data_dir: Path) -> Path:
    return Path(hf_hub_download(repo, filename, cache_dir=str(data_dir / "hf")))


def gpt2_tokenizer(data_dir: Path = DATA) -> Tokenizer:
    return Tokenizer.from_file(str(_fetch(GPT2_REPO, "tokenizer.json", data_dir)))


def load_gpt2(data_dir: Path = DATA) -> Loaded:
    from safetensors.torch import load_file

    cfg_json = json.loads(_fetch(GPT2_REPO, "config.json", data_dir).read_text())
    sd = load_file(str(_fetch(GPT2_REPO, "model.safetensors", data_dir)))
    n_heads = cfg_json["n_head"]
    cfg = Config(
        n_layers=cfg_json["n_layer"], d_model=cfg_json["n_embd"], n_heads=n_heads,
        d_head=cfg_json["n_embd"] // n_heads, d_mlp=4 * cfg_json["n_embd"],
        d_vocab=cfg_json["vocab_size"], n_ctx=cfg_json["n_positions"],
        act_fn=cfg_json.get("activation_function", "gelu_new"), normalization="LN",
        eps=cfg_json.get("layer_norm_epsilon", 1e-5),
    )
    model = Transformer(cfg, gpt2_hf_to_tl(sd, n_heads))
    return Loaded("gpt2-small", model, gpt2_tokenizer(data_dir), prepend_bos=True)


class _SafeUnpickler(pickle.Unpickler):
    """only allows the few globals that interpbench config pickles use."""

    def find_class(self, module, name):
        import numpy as np

        if (module, name) == ("torch", "device"):
            return lambda *a, **k: "cpu"
        if module == "torch" and name in ("float32", "float16", "bfloat16", "float64"):
            return getattr(torch, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "scalar":
            return lambda dtype, data=b"": np.frombuffer(data, dtype=dtype)[0] if data else None
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_unpickle(raw: bytes):
    return _SafeUnpickler(io.BytesIO(raw)).load()


def _hook_to_node(hook: str) -> str:
    """'blocks.2.attn.hook_z[1]' -> 'a2.1', 'blocks.0.mlp.hook_post' -> 'm0'."""
    parts = hook.split(".")
    if "attn" in parts:
        head = hook.split("[")[1].rstrip("]")
        return f"a{parts[1]}.{head}"
    if "mlp" in parts:
        return f"m{parts[1]}"
    if hook.endswith("hook_resid_pre") and parts[1] == "0":
        return "embed"
    if "resid_post" in hook:
        return "out"
    return hook


def edges_to_nodes(edges) -> list[str]:
    nodes = []
    for e in edges:
        for hook in e:
            n = _hook_to_node(hook)
            if n not in ("embed", "out") and n not in nodes:
                nodes.append(n)
    return nodes


# the iit ioi dataset left-pads every prompt with eos to the longest template
# (bos + 25 tokens) and drops the final IO token, so the model only works at
# total length 24. a sweep of lengths 20..28 on 60 BABA prompts gave top-1 IO
# accuracy 1.0 at 24 and at most 0.32 elsewhere (see docs/results.md).
INTERPBENCH_FIXED_LEN = {"ioi": 24}


def load_interpbench(case: str = "ioi", data_dir: Path = DATA) -> Loaded:
    """load one interpbench case (a directory in the hf repo, e.g. 'ioi' or '11')."""
    raw_cfg = safe_unpickle(_fetch(INTERPBENCH_REPO, f"{case}/ll_model_cfg.pkl", data_dir).read_bytes())
    edges = safe_unpickle(_fetch(INTERPBENCH_REPO, f"{case}/edges.pkl", data_dir).read_bytes())
    meta = json.loads(_fetch(INTERPBENCH_REPO, f"{case}/meta.json", data_dir).read_text())
    sd = torch.load(_fetch(INTERPBENCH_REPO, f"{case}/ll_model.pth", data_dir), map_location="cpu", weights_only=True)
    if raw_cfg.get("attn_only") or raw_cfg.get("normalization_type") not in ("LN", "LNPre"):
        raise NotImplementedError(f"case {case}: unsupported cfg {raw_cfg.get('normalization_type')}, attn_only={raw_cfg.get('attn_only')}")
    cfg = Config(
        n_layers=raw_cfg["n_layers"], d_model=raw_cfg["d_model"], n_heads=raw_cfg["n_heads"],
        d_head=raw_cfg["d_head"], d_mlp=raw_cfg["d_mlp"], d_vocab=raw_cfg["d_vocab"],
        n_ctx=raw_cfg["n_ctx"], act_fn=raw_cfg["act_fn"], normalization=raw_cfg["normalization_type"],
        eps=raw_cfg.get("eps", 1e-5),
    )
    if "unembed.b_U" not in sd:
        sd["unembed.b_U"] = torch.zeros(cfg.d_vocab)
    model = Transformer(cfg, sd)
    if raw_cfg.get("tokenizer_name") not in (None, "gpt2"):
        raise NotImplementedError("only gpt2-tokenized interpbench cases (ioi) are wired up")
    return Loaded(
        f"interpbench-{case}", model, gpt2_tokenizer(data_dir),
        prepend_bos=bool(raw_cfg.get("default_prepend_bos", True)),
        fixed_len=INTERPBENCH_FIXED_LEN.get(case),
        ground_truth={"edges": [list(e) for e in edges], "nodes": edges_to_nodes(edges)},
        meta=meta,
    )
