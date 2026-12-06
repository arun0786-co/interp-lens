"""rank nodes by single-node ablation and edges by eap on InterpBench cases, score against ground truth.

usage (main env; tracr cases need data/tracr/case_<id>.json from scripts/export_tracr.py):
  python scripts/rank_cases.py --cases 3,4,13,21,2,97 --ioi --n 200 --out results/rank_cases.json

per case:
  - clean accuracy of the loaded model against the tracr targets (checks the vocab
    and the loader; a wrong token order shows up as low accuracy)
  - node ranking by |mean metric change| under zero and resample ablation, and by
    |eap node attribution|; edge ranking by eap
  - against the ground truth from edges.pkl: precision at the true k (= f1 when the
    k is known), f1 at the largest gap (hidden k), auroc
  - study_eligible: neither zero nor resample ablation reaches node f1 1.0 at known k
    (the selection rule in docs/study.md)
  - study_eligible_hidden_k: no combination of {zero, resample} x {gap, log gap} cut
    reaches node f1 1.0 (the hidden-k variant)
metric: tracr categorical = mean log-prob of the target class, numerical = minus mse,
over non-bos positions; ioi = logit(IO) - logit(S) at the last position.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from interp_lens.circuits import (  # noqa: E402
    ablation_scores, accuracy, eap_scores, f1, logit_diff_metric, rank_report, tracr_metric,
)
from interp_lens.engine import Engine  # noqa: E402
from interp_lens.loaders import load_interpbench  # noqa: E402


def score_case(model, clean, corrupt, metric, gt_nodes, gt_edges) -> dict:
    out = {}
    t0 = time.perf_counter()
    ab = ablation_scores(model, clean, corrupt, metric)
    out["ablation_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eap = eap_scores(model, clean, corrupt, metric)
    out["eap_seconds"] = time.perf_counter() - t0
    out["metric_clean"] = ab["base"]
    for tag in ("zero", "resample"):
        s = dict(zip(ab["names"], ab[tag]))
        out[f"{tag}_nodes"] = rank_report(s, gt_nodes)
        out[f"{tag}_scores"] = {k: round(v, 5) for k, v in s.items()}
    out["eap_nodes"] = rank_report(eap["nodes"], gt_nodes)
    out["eap_node_scores"] = {k: round(v, 5) for k, v in eap["nodes"].items()}
    gt_e = [tuple(e) for e in gt_edges]
    out["eap_edges"] = rank_report(eap["edges"], gt_e)
    k = len(gt_e)
    top = sorted(eap["edges"], key=lambda e: -eap["edges"][e])[:k]
    nodes_from_edges = {n for e in top for n in e if n not in ("embed", "out")}

    out["eap_nodes_from_top_k_edges"] = f1(nodes_from_edges, set(gt_nodes))
    out["eap_edge_scores_top20"] = [("->".join(e), round(eap["edges"][e], 5))
                                    for e in sorted(eap["edges"], key=lambda e: -eap["edges"][e])[:20]]
    out["n_candidate_edges"] = len(eap["edges"])
    best = max(out["zero_nodes"]["known_k"]["f1"], out["resample_nodes"]["known_k"]["f1"])
    out["single_node_best_known_k_f1"] = best
    out["study_eligible"] = best < 1.0
    # hidden-k variant: the cut is not given, so take the best of both gap rules on both ablations
    hid = max(out[f"{t}_nodes"][g]["f1"] for t in ("zero", "resample") for g in ("hidden_k_gap", "hidden_k_loggap"))
    out["single_node_best_hidden_k_f1"] = hid
    out["study_eligible_hidden_k"] = hid < 1.0
    return out


def run_tracr(case: str, n: int) -> dict:
    t0 = time.perf_counter()
    l = load_interpbench(case)
    m = l.model
    cat = l.meta["categorical"]
    clean = torch.tensor(l.data["clean"]["inputs"][:n])
    corrupt = torch.tensor(l.data["corrupt"]["inputs"][:n])
    tc = torch.tensor(l.data["clean"]["targets"][:n])
    tk = torch.tensor(l.data["corrupt"]["targets"][:n])
    with torch.no_grad():
        acc_clean = accuracy(m(clean)[0], tc, cat)
        acc_corrupt = accuracy(m(corrupt)[0], tk, cat)
    r = {
        "case": case, "task": l.meta["task"], "categorical": cat, "causal": m.cfg.causal,
        "n_layers": m.cfg.n_layers, "n_heads": m.cfg.n_heads, "d_model": m.cfg.d_model,
        "n_prompts": int(clean.shape[0]), "accuracy_clean": acc_clean, "accuracy_corrupt": acc_corrupt,
        "tracr_matches_rasp": l.data["clean"].get("tracr_matches_rasp"),
        "ground_truth_nodes": l.ground_truth["nodes"], "ground_truth_node_edges": l.ground_truth["node_edges"],
    }
    r.update(score_case(m, clean, corrupt, tracr_metric(tc, cat), l.ground_truth["nodes"], l.ground_truth["node_edges"]))
    r["wall_seconds"] = time.perf_counter() - t0
    return r


def run_ioi(n: int, seed: int) -> dict:
    from pilot_ioi import make_pairs

    t0 = time.perf_counter()
    l = load_interpbench("ioi")
    e = Engine(l)
    items = [it for it in make_pairs(n, seed) if len(e.tok.encode(it["prompt"]).ids) + 1 <= l.fixed_len]
    clean = torch.tensor([e.encode(it["prompt"]) for it in items])
    corrupt = torch.tensor([e.encode(it["source"]) for it in items])
    ans = torch.tensor([e.token_id(it["answer"]) for it in items])
    foil = torch.tensor([e.token_id(it["foil"]) for it in items])
    with torch.no_grad():
        acc = float((l.model(clean, last_only=True)[0].argmax(-1) == ans).float().mean())
    r = {"case": "ioi", "task": "ioi (BABA templates, resample = same template, new names)",
         "n_prompts": len(items), "accuracy_clean": acc,
         "ground_truth_nodes": l.ground_truth["nodes"], "ground_truth_node_edges": l.ground_truth["node_edges"]}
    r.update(score_case(l.model, clean, corrupt, logit_diff_metric(ans, foil), l.ground_truth["nodes"],
                        l.ground_truth["node_edges"]))
    r["wall_seconds"] = time.perf_counter() - t0
    return r


def summary_line(r: dict) -> str:
    g = lambda k, m="known_k": r[k][m]["f1"]
    return (f"{r['case']:>4} acc {r['accuracy_clean']:.3f} | k={len(r['ground_truth_nodes'])} "
            f"zero {g('zero_nodes'):.2f}/{g('zero_nodes', 'hidden_k_gap'):.2f} "
            f"res {g('resample_nodes'):.2f}/{g('resample_nodes', 'hidden_k_gap'):.2f} "
            f"eapN {g('eap_nodes'):.2f}/{g('eap_nodes', 'hidden_k_gap'):.2f} "
            f"| edges k={r['eap_edges']['k']} eapE {g('eap_edges'):.2f}/{g('eap_edges', 'hidden_k_gap'):.2f} "
            f"auroc {r['eap_edges']['auroc']:.2f} | eligible {r['study_eligible']} hidden-k {r['study_eligible_hidden_k']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="3,4,13,21,2,97")
    ap.add_argument("--ioi", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/rank_cases.json")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    t0 = time.perf_counter()
    res = {"n": a.n, "seed": a.seed, "torch": torch.__version__, "cases": [], "failed": []}
    names = [c for c in a.cases.split(",") if c] + (["ioi"] if a.ioi else [])
    for c in names:
        try:
            r = run_ioi(a.n, a.seed) if c == "ioi" else run_tracr(c, a.n)
        except Exception as ex:  # keep going, record the failure
            res["failed"].append({"case": c, "error": f"{type(ex).__name__}: {ex}"})
            print(f"{c} FAILED {type(ex).__name__}: {ex}", flush=True)
            continue
        res["cases"].append(r)
        print(summary_line(r), flush=True)
    res["wall_seconds"] = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out, f"({res['wall_seconds']:.1f} s)")


if __name__ == "__main__":
    main()
