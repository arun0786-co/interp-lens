"""ablation queries behind the ui: run, macro (all components) and meso (one head).

the metric is the logit difference answer - foil at the last position, the usual
ioi metric. with no foil it is the answer logit.

an intervention list looks like
  [{"kind": "head", "layer": 9, "head": 9, "scale": 0.0},
   {"kind": "mlp", "layer": 0, "scale": 0.0}]
scale 0 is zero ablation, 1 is no-op, other values scale the component output.
"""

from __future__ import annotations

import time

import torch

from .loaders import Loaded

EOS = 50256

EXAMPLES = {
    "ioi": {
        "prompt": "When Mary and John went to the store, John gave a drink to",
        "answer": " Mary",
        "foil": " John",
    },
    "ioi-then": {
        "prompt": "Then, Sarah and Paul went to the school. Paul gave a ring to",
        "answer": " Sarah",
        "foil": " Paul",
    },
}


class Engine:
    def __init__(self, loaded: Loaded):
        self.l = loaded
        self.model = loaded.model
        self.cfg = loaded.model.cfg
        self.tok = loaded.tokenizer

    # tokens

    def encode(self, prompt: str) -> list[int]:
        ids = self.tok.encode(prompt).ids
        if self.l.prepend_bos:
            ids = [self.l.bos_id] + ids
        if self.l.fixed_len is not None:
            if len(ids) > self.l.fixed_len:
                raise ValueError(f"prompt is {len(ids)} tokens, model needs <= {self.l.fixed_len}")
            ids = [self.l.bos_id] * (self.l.fixed_len - len(ids)) + ids
        return ids

    def token_id(self, s: str) -> int:
        """id of an answer token in the output vocabulary."""
        if self.l.out_vocab is not None:
            if s.strip() not in self.l.out_vocab:
                raise ValueError(f"{s!r} is not an output label; labels: {self.l.out_vocab}")
            return self.l.out_vocab.index(s.strip())
        ids = self.tok.encode(s).ids
        if not ids:
            raise ValueError(f"empty token for {s!r}")
        return ids[0]

    def decode_each(self, ids: list[int]) -> list[str]:
        return [self.tok.decode([i], skip_special_tokens=False) for i in ids]

    # interventions

    def scales(self, interventions: list[dict] | None, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        hs = torch.ones(batch, self.cfg.n_layers, self.cfg.n_heads)
        ms = torch.ones(batch, self.cfg.n_layers)
        for iv in interventions or []:
            layer = int(iv["layer"])
            if not 0 <= layer < self.cfg.n_layers:
                raise ValueError(f"layer {layer} out of range")
            if iv["kind"] == "head":
                head = int(iv["head"])
                if not 0 <= head < self.cfg.n_heads:
                    raise ValueError(f"head {head} out of range")
                hs[:, layer, head] = float(iv["scale"])
            elif iv["kind"] == "mlp":
                ms[:, layer] = float(iv["scale"])
            else:
                raise ValueError(f"unknown kind {iv['kind']}")
        return hs, ms

    def _metric(self, last_logits: torch.Tensor, answer: str, foil: str | None) -> torch.Tensor:
        a = last_logits[..., self.token_id(answer)]
        if foil:
            return a - last_logits[..., self.token_id(foil)]
        return a

    def _top(self, last: torch.Tensor, k: int = 5) -> list[dict]:
        p = last.softmax(-1)
        k = min(k, last.shape[-1])
        v, i = p.topk(k)
        if self.l.out_vocab is not None:
            return [{"token": self.l.out_vocab[int(t)], "prob": float(x)} for x, t in zip(v, i)]
        return [{"token": self.tok.decode([int(t)]), "prob": float(x)} for x, t in zip(v, i)]

    # queries

    def run(self, prompt: str, answer: str, foil: str | None = None, interventions: list[dict] | None = None) -> dict:
        ids = self.encode(prompt)
        hs, ms = self.scales(interventions)
        last, _ = self.model(torch.tensor([ids]), hs, ms, last_only=True)
        return {
            "tokens": self.decode_each(ids),
            "metric": float(self._metric(last[0], answer, foil)),
            "answer_prob": float(last[0].softmax(-1)[self.token_id(answer)]),
            "top": self._top(last[0]),
        }

    def macro(self, prompt: str, answer: str, foil: str | None = None,
              interventions: list[dict] | None = None, chunk: int = 64) -> dict:
        """zero-ablate each head and each mlp alone (on top of the given interventions).

        returns metric deltas (ablated - base) as heads[layer][head] and mlps[layer].
        """
        t0 = time.perf_counter()
        c = self.cfg
        ids = torch.tensor([self.encode(prompt)])
        comps = [("head", l, h) for l in range(c.n_layers) for h in range(c.n_heads)]
        comps += [("mlp", l, None) for l in range(c.n_layers)]
        base_h, base_m = self.scales(interventions)
        hs = base_h.repeat(len(comps) + 1, 1, 1)
        ms = base_m.repeat(len(comps) + 1, 1)
        for i, (kind, l, h) in enumerate(comps, start=1):
            if kind == "head":
                hs[i, l, h] = 0.0
            else:
                ms[i, l] = 0.0
        vals = []
        for s in range(0, hs.shape[0], chunk):
            e = min(s + chunk, hs.shape[0])
            last, _ = self.model(ids.expand(e - s, -1), hs[s:e], ms[s:e], last_only=True)
            vals.append(self._metric(last, answer, foil))
        vals = torch.cat(vals)
        base = float(vals[0])
        d = (vals[1:] - vals[0]).tolist()
        nh = c.n_layers * c.n_heads
        return {
            "base": base,
            "heads": [d[l * c.n_heads:(l + 1) * c.n_heads] for l in range(c.n_layers)],
            "mlps": d[nh:],
            "seconds": time.perf_counter() - t0,
        }

    def head(self, prompt: str, layer: int, head: int, scale: float, answer: str,
             foil: str | None = None, interventions: list[dict] | None = None) -> dict:
        """attention pattern of one head plus the metric with and without scaling it."""
        ids = self.encode(prompt)
        x = torch.tensor([ids, ids])
        hs, ms = self.scales(interventions, batch=2)
        hs[1, layer, head] = float(scale)
        logits, cache = self.model(x, hs, ms, keep_patterns=True)
        last = logits[:, -1]
        m = self._metric(last, answer, foil)
        pattern = cache["pattern"][layer][0, head]
        return {
            "layer": layer,
            "head": head,
            "scale": float(scale),
            "tokens": self.decode_each(ids),
            "pattern": [[round(float(v), 4) for v in row] for row in pattern],
            "before": {"metric": float(m[0]), "top": self._top(last[0])},
            "after": {"metric": float(m[1]), "top": self._top(last[1])},
        }
