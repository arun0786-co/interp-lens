"""sweep the total input length for interpbench ioi: top-1 = IO accuracy per length.

prompts are bos + text, left-padded with <|endoftext|> to the length. prompts
longer than the length are skipped and counted. cpu, a few seconds.

usage: python scripts/pad_sweep.py --n 60 --out results/pad_sweep.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot_ioi import make_pairs

from interp_lens.engine import Engine
from interp_lens.loaders import load_interpbench


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lengths", default="20-28")
    ap.add_argument("--out", default="results/pad_sweep.json")
    a = ap.parse_args()
    lo, hi = map(int, a.lengths.split("-"))
    e = Engine(load_interpbench("ioi"))
    items = make_pairs(a.n, a.seed)
    rows = []
    for length in range(lo, hi + 1):
        e.l.fixed_len = length
        ok = n = 0
        for it in items:
            try:
                r = e.run(it["prompt"], it["answer"], it["foil"])
            except ValueError:
                continue
            n += 1
            ok += r["top"][0]["token"] == it["answer"]
        rows.append({"length": length, "n": n, "skipped": len(items) - n, "acc": round(ok / n, 3) if n else None})
        print(rows[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"n": a.n, "seed": a.seed, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
