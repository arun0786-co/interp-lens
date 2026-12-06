"""diagnose a tracr case whose loaded model disagrees with the exported targets.

  python scripts/check_case.py --case 13

prints clean accuracy per position, with causal on and off, and for every
permutation of the output labels (a wrong label order shows up as one
permutation scoring high).
"""

from __future__ import annotations

import argparse
import itertools

import torch

from interp_lens.circuits import accuracy
from interp_lens.loaders import load_interpbench


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    l = load_interpbench(a.case)
    m = l.model
    x = torch.tensor(l.data["clean"]["inputs"][: a.n])
    y = torch.tensor(l.data["clean"]["targets"][: a.n])
    cat = l.meta["categorical"]
    print("case", a.case, l.meta["task"], "| cfg causal", m.cfg.causal, "| labels", l.out_vocab)
    for causal in (m.cfg.causal, not m.cfg.causal):
        m.cfg.causal = causal
        with torch.no_grad():
            lg = m(x)[0]
        print(f"causal={causal}: acc {accuracy(lg, y, cat):.3f}")
        if cat:
            pred = lg[:, 1:].argmax(-1)
            t = y[:, 1:]
            print("  per position:", [round(float((pred[:, i] == t[:, i]).float().mean()), 2) for i in range(t.shape[1])])
            print("  pred hist:", torch.bincount(pred.flatten(), minlength=lg.shape[-1]).tolist(),
                  "target hist:", torch.bincount(t.clamp(min=0).flatten(), minlength=lg.shape[-1]).tolist())
            if lg.shape[-1] <= 6:
                for perm in itertools.permutations(range(lg.shape[-1])):
                    acc = float((torch.tensor(perm)[pred] == t).float().mean())
                    print("  perm", perm, f"{acc:.3f}")
            # does it predict the trend of the previous pair (shift by one)?
            print("  pred[i] vs target[i-1]:", round(float((pred[:, 1:] == t[:, :-1]).float().mean()), 3),
                  "pred[i] vs target[i+1]:", round(float((pred[:, :-1] == t[:, 1:]).float().mean()), 3))


if __name__ == "__main__":
    main()
