"""markdown summary of one or more rank_cases.py result files.

  python scripts/summarize_ranks.py results/rank_cases.json results/rank_cases_more.json [--min-acc 0.99]

one row per case: clean accuracy, circuit size, best known-k and hidden-k node f1 of the
single-node ranking, and the two study selection flags. cases below --min-acc are listed
but marked, since ablation numbers on a model that fails its task mean little.
"""

from __future__ import annotations

import argparse
import json


def hidden_best(r: dict) -> float:
    """same rule as rank_cases.py (older result files lack the field)."""
    return max(r[f"{t}_nodes"][g]["f1"] for t in ("zero", "resample") for g in ("hidden_k_gap", "hidden_k_loggap"))


def row(r: dict, min_acc: float) -> str:
    g = lambda k, m: r[k][m]["f1"]
    ok = r["accuracy_clean"] >= min_acc
    shape = f"{r['n_layers']}x{r['n_heads']}" if "n_layers" in r else "6x4"
    task = r["task"][:48].replace("|", "/")
    return (f"| {r['case']} | {task} | {shape} | {r['accuracy_clean']:.3f}{'' if ok else ' (low)'} "
            f"| {len(r['ground_truth_nodes'])} "
            f"| {g('zero_nodes', 'known_k'):.2f} / {g('resample_nodes', 'known_k'):.2f} "
            f"| {hidden_best(r):.2f} "
            f"| {g('eap_nodes', 'known_k'):.2f} "
            f"| {'yes' if r['study_eligible'] else 'no'} | {'yes' if hidden_best(r) < 1.0 else 'no'} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-acc", type=float, default=0.99)
    a = ap.parse_args()
    rows, failed = [], []
    for f in a.files:
        d = json.load(open(f))
        rows += d["cases"]
        failed += d.get("failed", [])
    print("| case | task | LxH | clean acc | k | known-k f1 zero / res | hidden-k best f1 | eap node f1 | eligible (known k) | eligible (hidden k) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(row(r, a.min_acc))
    good = [r for r in rows if r["accuracy_clean"] >= a.min_acc]
    print()
    print(f"{len(rows)} cases ranked, {len(good)} with clean acc >= {a.min_acc}; "
          f"eligible known k: {[r['case'] for r in good if r['study_eligible']]}; "
          f"eligible hidden k: {[r['case'] for r in good if hidden_best(r) < 1.0]}; "
          f"low acc: {[r['case'] for r in rows if r['accuracy_clean'] < a.min_acc]}")
    if failed:
        print("failed:", "; ".join(f"{x['case']}: {x['error'][:120]}" for x in failed))


if __name__ == "__main__":
    main()
