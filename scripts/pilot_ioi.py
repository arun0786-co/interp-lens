"""pilot: single-component ablation scores on ioi prompts, gpt-2 small and interpbench ioi.

answers two questions before any human study:
  1. does the tool's macro view reproduce known ioi heads in gpt-2 small?
  2. on interpbench ioi, does plain single-node ablation ranking already recover the
     ground-truth circuit? if yes, the circuit-finding task is too easy for a study
     (the kill criterion in docs/plan.md).

usage: python scripts/pilot_ioi.py --n 60 --out results/pilot_ioi.json
cpu only, about 3-4 minutes on an m-series mac.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from interp_lens.engine import Engine
from interp_lens.loaders import load_gpt2, load_interpbench

# templates, names, places and objects copied from cybershiptrooper/iit,
# iit/tasks/ioi/ioi_config.py (BABA_TEMPLATES, NAMES, PLACES, OBJECTS); that file
# is itself adapted from redwoodresearch/Easy-Transformer's ioi_dataset.py.
BABA_TEMPLATES = [
    'Then, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]',
    'Then, [B] and [A] had a lot of fun at the [PLACE]. [B] gave a [OBJECT] to [A]',
    'Then, [B] and [A] were working at the [PLACE]. [B] decided to give a [OBJECT] to [A]',
    'Then, [B] and [A] were thinking about going to the [PLACE]. [B] wanted to give a [OBJECT] to [A]',
    'Then, [B] and [A] had a long argument, and afterwards [B] said to [A]',
    'After [B] and [A] went to the [PLACE], [B] gave a [OBJECT] to [A]',
    'When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give it to [A]',
    'When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give the [OBJECT] to [A]',
    'While [B] and [A] were working at the [PLACE], [B] gave a [OBJECT] to [A]',
    'While [B] and [A] were commuting to the [PLACE], [B] gave a [OBJECT] to [A]',
    'After the lunch, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]',
    'Afterwards, [B] and [A] went to the [PLACE]. [B] gave a [OBJECT] to [A]',
    'Then, [B] and [A] had a long argument. Afterwards [B] said to [A]',
    'The [PLACE] [B] and [A] went to had a [OBJECT]. [B] gave it to [A]',
    'Friends [B] and [A] found a [OBJECT] at the [PLACE]. [B] gave it to [A]',
]
NAMES = """Michael Christopher Jessica Matthew Ashley Jennifer Joshua Amanda Daniel David James Robert
John Joseph Andrew Ryan Brandon Jason Justin Sarah William Jonathan Stephanie Brian Nicole Nicholas
Anthony Heather Eric Elizabeth Adam Megan Melissa Kevin Steven Thomas Timothy Christina Kyle Rachel
Laura Lauren Amber Brittany Danielle Richard Kimberly Jeffrey Amy Crystal Michelle Tiffany Jeremy
Benjamin Mark Emily Aaron Charles Rebecca Jacob Stephen Patrick Sean Erin Jamie Kelly Samantha Nathan
Sara Dustin Paul Angela Tyler Scott Katherine Andrea Gregory Erica Mary Travis Lisa Kenneth Bryan
Lindsey Kristen Jose Alexander Jesse Katie Lindsay Shannon Vanessa Courtney Christine Alicia Cody
Allison Bradley Samuel""".split()
PLACES = ["store", "garden", "restaurant", "school", "hospital", "office", "house", "station"]
OBJECTS = ["ring", "kiss", "bone", "basketball", "computer", "necklace", "drink", "snack"]

# head classes from wang et al. 2022 (arXiv 2211.00593), sections 3.1-3.4
WANG = {
    "name_mover": ["a9.6", "a9.9", "a10.0"],
    "negative_name_mover": ["a10.7", "a11.10"],
    "s_inhibition": ["a7.3", "a7.9", "a8.6", "a8.10"],
}


def fill(template: str, a: str, b: str, place: str, obj: str) -> str:
    s = template.replace("[PLACE]", place).replace("[OBJECT]", obj)
    s = s.replace("[A]", a).replace("[B]", b)
    return s


def make_pairs(n: int, seed: int) -> list[dict]:
    """each item: clean prompt and a resample source with the same template and nouns but new names."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = rng.choice(BABA_TEMPLATES)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
        a, b, c, d = rng.sample(NAMES, 4)
        full = fill(t, a, b, place, obj)
        src = fill(t, c, d, place, obj)
        cut = full.rsplit(" ", 1)[0]  # drop the final IO name
        out.append({"prompt": cut, "answer": " " + a, "foil": " " + b, "source": src.rsplit(" ", 1)[0]})
    return out


def node_names(cfg) -> list[str]:
    return [f"a{l}.{h}" for l in range(cfg.n_layers) for h in range(cfg.n_heads)] + [f"m{l}" for l in range(cfg.n_layers)]


@torch.no_grad()
def resample_scores(e: Engine, item: dict) -> torch.Tensor:
    """metric delta when each component's activation is replaced by the source prompt's."""
    c = e.cfg
    ids = torch.tensor([e.encode(item["prompt"])])
    src = torch.tensor([e.encode(item["source"])])
    if src.shape != ids.shape:
        raise ValueError("source and prompt token lengths differ")
    _, cs = e.model(src, keep_acts=True)
    z_src = torch.stack(cs["z"], 1)  # [1, L, H, t, dh]
    m_src = torch.stack(cs["mlp"], 1)  # [1, L, t, d]
    nh = c.n_layers * c.n_heads
    n = nh + c.n_layers + 1
    zm = torch.zeros(n, c.n_layers, c.n_heads, dtype=torch.bool)
    mm = torch.zeros(n, c.n_layers, dtype=torch.bool)
    for i in range(nh):
        zm[i + 1, i // c.n_heads, i % c.n_heads] = True
    for l in range(c.n_layers):
        mm[nh + 1 + l, l] = True
    vals = []
    for s in range(0, n, 32):
        e_ = min(s + 32, n)
        b = e_ - s
        last, _ = e.model(ids.expand(b, -1), patch={
            "z_src": z_src.expand(b, -1, -1, -1, -1), "z_mask": zm[s:e_],
            "mlp_src": m_src.expand(b, -1, -1, -1), "mlp_mask": mm[s:e_]}, last_only=True)
        vals.append(e._metric(last, item["answer"], item["foil"]))
    vals = torch.cat(vals)
    return vals[1:] - vals[0]


def auroc(scores: list[float], positive: list[bool]) -> float:
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def evaluate(e: Engine, items: list[dict]) -> dict:
    names = node_names(e.cfg)
    zero, res, clean, correct, t_macro = [], [], [], [], []
    for it in items:
        r = e.run(it["prompt"], it["answer"], it["foil"])
        clean.append(r["metric"])
        correct.append(r["top"][0]["token"] == it["answer"])
        t0 = time.perf_counter()
        m = e.macro(it["prompt"], it["answer"], it["foil"])
        t_macro.append(time.perf_counter() - t0)
        zero.append(torch.tensor([v for row in m["heads"] for v in row] + m["mlps"]))
        res.append(resample_scores(e, it))
    zero_m = torch.stack(zero).mean(0)
    res_m = torch.stack(res).mean(0)
    out = {
        "model": e.l.name,
        "n_prompts": len(items),
        "clean_logit_diff_mean": float(torch.tensor(clean).mean()),
        "clean_top1_is_answer": float(sum(correct) / len(correct)),
        "macro_seconds_median": float(torch.tensor(t_macro).median()),
        "n_components": len(names),
    }
    for tag, s in (("zero", zero_m), ("resample", res_m)):
        order = s.argsort()  # most negative first
        out[f"{tag}_most_negative"] = [(names[i], round(float(s[i]), 3)) for i in order[:10]]
        out[f"{tag}_most_positive"] = [(names[i], round(float(s[i]), 3)) for i in order.flip(0)[:5]]
        out[f"{tag}_all"] = {n: round(float(v), 4) for n, v in zip(names, s)}
    gt = e.l.ground_truth.get("nodes", [])
    if gt:
        out["ground_truth_nodes"] = gt
        for tag, s in (("zero", zero_m), ("resample", res_m)):
            mag = s.abs().tolist()
            rank = sorted(range(len(names)), key=lambda i: -mag[i])
            top_k = [names[i] for i in rank[: len(gt)]]
            out[f"{tag}_top{len(gt)}_by_abs"] = top_k
            out[f"{tag}_precision_at_{len(gt)}"] = len(set(top_k) & set(gt)) / len(gt)
            out[f"{tag}_auroc_abs"] = auroc(mag, [n in gt for n in names])
            out[f"{tag}_gt_ranks"] = {g: rank.index(names.index(g)) + 1 for g in gt}
    else:
        for tag in ("zero", "resample"):
            s = out[f"{tag}_all"]
            neg10 = [n for n, _ in out[f"{tag}_most_negative"]]
            pos5 = [n for n, _ in out[f"{tag}_most_positive"]]
            out[f"{tag}_wang_overlap"] = {
                "name_movers_in_10_most_negative": [h for h in WANG["name_mover"] if h in neg10],
                "negative_name_movers_in_5_most_positive": [h for h in WANG["negative_name_mover"] if h in pos5],
                "s_inhibition_in_10_most_negative": [h for h in WANG["s_inhibition"] if h in neg10],
                "values": {h: s[h] for k in WANG.values() for h in k},
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="gpt2,interpbench-ioi")
    ap.add_argument("--out", default="results/pilot_ioi.json")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    items = make_pairs(a.n, a.seed)
    results = {"n": a.n, "seed": a.seed, "torch": torch.__version__, "models": []}
    for name in a.models.split(","):
        t0 = time.perf_counter()
        e = Engine(load_gpt2() if name == "gpt2" else load_interpbench(name.removeprefix("interpbench-")))
        if e.l.fixed_len:
            keep = [it for it in items if len(e.tok.encode(it["prompt"]).ids) + 1 <= e.l.fixed_len]
        else:
            keep = items
        r = evaluate(e, keep)
        r["wall_seconds"] = time.perf_counter() - t0
        results["models"].append(r)
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_all")}, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
