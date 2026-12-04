import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from interp_lens.engine import Engine
from interp_lens.loaders import Loaded
from interp_lens.model import Config, Transformer

WORDS = ["<eos>", "when", "mary", "and", "john", "went", "to", "the", "store", ",", "gave", "a", "drink"]


def tiny_tokenizer() -> Tokenizer:
    vocab = {w: i for i, w in enumerate(WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def random_state(cfg: Config, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: 0.3 * torch.randn(*s, generator=g)
    sd = {"embed.W_E": r(cfg.d_vocab, cfg.d_model), "pos_embed.W_pos": r(cfg.n_ctx, cfg.d_model),
          "unembed.W_U": r(cfg.d_model, cfg.d_vocab), "unembed.b_U": r(cfg.d_vocab),
          "ln_final.w": 1 + r(cfg.d_model), "ln_final.b": r(cfg.d_model)}
    for l in range(cfg.n_layers):
        p = f"blocks.{l}"
        for n in ("ln1", "ln2"):
            sd[f"{p}.{n}.w"] = 1 + r(cfg.d_model)
            sd[f"{p}.{n}.b"] = r(cfg.d_model)
        for n in "QKV":
            sd[f"{p}.attn.W_{n}"] = r(cfg.n_heads, cfg.d_model, cfg.d_head)
            sd[f"{p}.attn.b_{n}"] = r(cfg.n_heads, cfg.d_head)
        sd[f"{p}.attn.W_O"] = r(cfg.n_heads, cfg.d_head, cfg.d_model)
        sd[f"{p}.attn.b_O"] = r(cfg.d_model)
        sd[f"{p}.mlp.W_in"] = r(cfg.d_model, cfg.d_mlp)
        sd[f"{p}.mlp.b_in"] = r(cfg.d_mlp)
        sd[f"{p}.mlp.W_out"] = r(cfg.d_mlp, cfg.d_model)
        sd[f"{p}.mlp.b_out"] = r(cfg.d_model)
    return sd


@pytest.fixture(scope="session")
def tiny_engine() -> Engine:
    cfg = Config(n_layers=2, d_model=16, n_heads=3, d_head=4, d_mlp=32, d_vocab=len(WORDS), n_ctx=32)
    loaded = Loaded("tiny", Transformer(cfg, random_state(cfg)), tiny_tokenizer(), prepend_bos=False)
    return Engine(loaded)
