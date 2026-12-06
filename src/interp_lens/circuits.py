"""node ranking by ablation, edge attribution patching (eap) and scoring against ground truth.

nodes are heads "a{layer}.{head}" and mlps "m{layer}"; graph-only nodes are
"embed" (token + position embedding) and "out" (the final residual stream).

eap (Syed et al. 2023, https://arxiv.org/abs/2310.10348): the score of edge u -> v
is (out_u(corrupt) - out_u(clean)) . d metric / d in_v, summed over positions and
averaged over the batch, with the gradient taken on the clean input. a head reads
its input three times (q, k, v); the edge score is the largest |score| of the three,
since interpbench promotes q/k/v to the head. the attribution-patching node score
is the same product with the gradient of the node's output, which is the signed sum
of its outgoing edge scores.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from .model import Transformer

Metric = Callable[[torch.Tensor], torch.Tensor]  # logits [b, t, V] -> scalar


def node_names(cfg) -> list[str]:
    return [f"a{l}.{h}" for l in range(cfg.n_layers) for h in range(cfg.n_heads)] + [f"m{l}" for l in range(cfg.n_layers)]


def graph_order(cfg) -> list[str]:
    """embed, then per layer its heads then its mlp, then out."""
    out = ["embed"]
    for l in range(cfg.n_layers):
        out += [f"a{l}.{h}" for h in range(cfg.n_heads)] + [f"m{l}"]
    return out + ["out"]


def candidate_edges(cfg) -> list[tuple[str, str]]:
    """every edge u -> v where v reads the residual stream u writes to."""
    order = graph_order(cfg)
    pos = {n: i for i, n in enumerate(order)}
    layer = lambda n: int(n[1:].split(".")[0]) if n[0] in "am" else None
    edges = []
    for u in order[:-1]:
        for v in order[1:]:
            if pos[u] >= pos[v]:
                continue
            if u[0] == "a" and v[0] == "a" and layer(u) == layer(v):
                continue
            edges.append((u, v))
    return edges


# metrics


def tracr_metric(targets: torch.Tensor, categorical: bool) -> Metric:
    """categorical: mean log-prob of the target class; numerical: minus mean squared error.

    position 0 (bos) and targets < 0 (no defined output) are not scored.
    """
    targets = targets.clone()

    def m(logits: torch.Tensor) -> torch.Tensor:
        if categorical:
            t = targets[:, 1:].long()
            valid = t >= 0
            lp = logits[:, 1:].log_softmax(-1).gather(-1, t.clamp(min=0)[..., None])[..., 0]
            return (lp * valid).sum() / valid.sum()
        return -((logits[:, 1:, 0] - targets[:, 1:].float()) ** 2).mean()

    return m


def accuracy(logits: torch.Tensor, targets: torch.Tensor, categorical: bool, atol: float = 0.05) -> float:
    """fraction of scored positions the model gets right (argmax, or within atol)."""
    if categorical:
        t = targets[:, 1:].long()
        valid = t >= 0
        return float(((logits[:, 1:].argmax(-1) == t) & valid).sum() / valid.sum())
    return float(((logits[:, 1:, 0] - targets[:, 1:].float()).abs() < atol).float().mean())


def logit_diff_metric(answer: torch.Tensor, foil: torch.Tensor) -> Metric:
    """ioi: mean of logit(answer) - logit(foil) at the last position."""

    def m(logits: torch.Tensor) -> torch.Tensor:
        last = logits[:, -1]
        return (last.gather(-1, answer[:, None]) - last.gather(-1, foil[:, None])).mean()

    return m


# single-node ablation


@torch.no_grad()
def ablation_scores(model: Transformer, clean: torch.Tensor, corrupt: torch.Tensor, metric: Metric) -> dict:
    """mean metric change when each node alone is zero-ablated or resampled from corrupt[i]."""
    c = model.cfg
    names = node_names(c)
    base = float(metric(model(clean)[0]))
    _, cs = model(corrupt, keep_acts=True)
    z_src, m_src = torch.stack(cs["z"], 1), torch.stack(cs["mlp"], 1)
    b = clean.shape[0]
    zero, res = [], []
    for name in names:
        hs = torch.ones(1, c.n_layers, c.n_heads)
        ms = torch.ones(1, c.n_layers)
        zm = torch.zeros(b, c.n_layers, c.n_heads, dtype=torch.bool)
        mm = torch.zeros(b, c.n_layers, dtype=torch.bool)
        if name[0] == "a":
            l, h = map(int, name[1:].split("."))
            hs[0, l, h] = 0.0
            zm[:, l, h] = True
        else:
            l = int(name[1:])
            ms[0, l] = 0.0
            mm[:, l] = True
        zero.append(float(metric(model(clean, hs, ms)[0])) - base)
        logits, _ = model(clean, patch={"z_src": z_src, "z_mask": zm, "mlp_src": m_src, "mlp_mask": mm})
        res.append(float(metric(logits)) - base)
    return {"base": base, "names": names, "zero": zero, "resample": res}


# eap


def _split_zeros(model: Transformer, b: int, t: int, grad: bool) -> dict:
    c = model.cfg
    z = lambda *s: torch.zeros(*s, requires_grad=grad)
    return {"q": z(b, c.n_layers, c.n_heads, t, c.d_model), "k": z(b, c.n_layers, c.n_heads, t, c.d_model),
            "v": z(b, c.n_layers, c.n_heads, t, c.d_model), "mlp": z(b, c.n_layers, t, c.d_model),
            "out": z(b, t, c.d_model)}


def _node_outputs(cache: dict, cfg) -> dict[str, torch.Tensor]:
    out = {"embed": cache["embed"]}
    for l in range(cfg.n_layers):
        for h in range(cfg.n_heads):
            out[f"a{l}.{h}"] = cache["result"][l][:, h]
        out[f"m{l}"] = cache["mlp"][l]
    return out


def eap_scores(model: Transformer, clean: torch.Tensor, corrupt: torch.Tensor, metric: Metric) -> dict:
    """edge and node attribution scores (see module docstring)."""
    c = model.cfg
    b, t = clean.shape
    with torch.no_grad():
        _, cc = model.run(corrupt, split=_split_zeros(model, b, t, False))
    sp = _split_zeros(model, b, t, True)
    logits, cl = model.run(clean, split=sp)
    m = metric(logits)
    m.backward()
    out_clean = {k: v.detach() for k, v in _node_outputs(cl, c).items()}
    out_corr = _node_outputs(cc, c)
    delta = {k: out_corr[k] - out_clean[k] for k in out_clean}

    def grads(v: str) -> list[torch.Tensor]:
        if v == "out":
            return [sp["out"].grad]
        if v[0] == "m":
            return [sp["mlp"].grad[:, int(v[1:])]]
        l, h = map(int, v[1:].split("."))
        return [sp[x].grad[:, l, h] for x in "qkv"]

    edges, raw = {}, {}
    for u, v in candidate_edges(c):
        s = [float((delta[u] * g).sum()) for g in grads(v)]  # metric is a batch mean, so g already has 1/b
        raw[(u, v)] = s
        edges[(u, v)] = max(abs(x) for x in s)
    nodes = {n: 0.0 for n in node_names(c)}
    for (u, v), s in raw.items():
        if u in nodes:
            nodes[u] += sum(s)
    return {"metric_clean": float(m.detach()), "edges": edges, "edges_raw": raw, "nodes": nodes}


# scoring


def auroc(scores: list[float], positive: list[bool]) -> float:
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def f1(pred: set, truth: set) -> dict:
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "n_pred": len(pred)}


def largest_gap_cut(scores: dict, log: bool = False) -> list:
    """keys above the largest drop between consecutive sorted |scores| (hidden k).

    log=True measures the drop in log(|score| + 1e-6 * max), which is less biased
    towards keeping only the single largest item.
    """
    items = sorted(scores.items(), key=lambda kv: -abs(kv[1]))
    if len(items) < 2:
        return [k for k, _ in items]
    vals = [abs(v) for _, v in items]
    if log:
        eps = 1e-6 * max(vals[0], 1e-12)
        vals = [math.log(v + eps) for v in vals]
    gaps = [vals[i] - vals[i + 1] for i in range(len(vals) - 1)]
    cut = max(range(len(gaps)), key=lambda i: gaps[i]) + 1
    return [k for k, _ in items[:cut]]


def rank_report(scores: dict, truth: list) -> dict:
    """known-k precision (= f1 when k = |truth|), hidden-k f1 at the largest gap, auroc, ranks."""
    truth_s = set(truth)
    keys = list(scores)
    mag = [abs(scores[k]) for k in keys]
    order = sorted(keys, key=lambda k: -abs(scores[k]))
    k = len(truth_s)
    out = {
        "k": k,
        "top_k": [_fmt(x) for x in order[:k]],
        "known_k": f1(set(order[:k]), truth_s),
        "hidden_k_gap": f1(set(largest_gap_cut(scores)), truth_s),
        "hidden_k_loggap": f1(set(largest_gap_cut(scores, log=True)), truth_s),
        "auroc": auroc(mag, [x in truth_s for x in keys]),
        "truth_ranks": {_fmt(x): order.index(x) + 1 for x in truth if x in scores},
        "best_non_truth": next((_fmt(x) for x in order if x not in truth_s), None),
    }
    out["truth_missing_from_candidates"] = [_fmt(x) for x in truth if x not in scores]
    return out


def _fmt(x) -> str:
    return "->".join(x) if isinstance(x, tuple) else str(x)
