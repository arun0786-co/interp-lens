"""export the vocabularies and datasets of tracr-style InterpBench cases.

runs in its own env with tracr (jax, dm-haiku), not in the main env:
  python scripts/export_tracr.py --ib PATH_TO_InterpBench_CHECKOUT --cases 3,4,13 --n 200

for each case it imports the case's RASP program from the InterpBench code
(github.com/FlyingPumba/InterpBench), compiles it with tracr exactly as
TracrBenchmarkCase.get_tracr_output does (same vocab, max_seq_len - 1, BOS/PAD,
causal flag), and writes data/tracr/case_<id>.json with
  input_encoding  token -> id of the compiled model (the LL model uses the same ids)
  output_labels   label of each output logit (categorical cases), else null
  clean, corrupt  n full-length inputs each (seeds 42 and 43, sampled like
                  TracrBenchmarkCase.sample_data) and the compiled tracr model's
                  outputs as targets (InterpBench trains against these)
the full InterpBench package needs transformer_lens, iit, acdc and more; only the
case files are needed here, so their base class is replaced with a small stub
that has the same defaults (max_seq_len 10, causal True).
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

BOS, PAD = "BOS", "PAD"


class _StubCase:
    """same defaults as circuits_benchmark TracrBenchmarkCase / BenchmarkCase."""

    def get_max_seq_len(self) -> int:
        return 10

    def get_min_seq_len(self) -> int:
        return 4

    def supports_causal_masking(self) -> bool:
        return True

    def is_trivial(self) -> bool:
        return False


def _install_stub() -> None:
    # newer case files subclass TracrBenchmarkCase; june 2024 ones (e.g. 8c785c4) subclass
    # BenchmarkCase, whose module imports torch. both had the same defaults.
    for mod, cls in (("tracr_benchmark_case", "TracrBenchmarkCase"), ("benchmark_case", "BenchmarkCase")):
        m = types.ModuleType(f"circuits_benchmark.benchmark.{mod}")
        setattr(m, cls, _StubCase)
        sys.modules[m.__name__] = m


def _git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def _key(v) -> str:
    return str(v)


def _labels(spaces) -> list[str]:
    """rasp labels whose basis directions are in these spaces (as InterpBench's tracr_circuits_builder)."""
    out = set()
    for sp in spaces:
        for b in sp.basis:
            if (b.name == "one" and b.value is None) or (b.name == "tokens" and b.value == BOS):
                continue
            out.add(b.name)
    return sorted(out)


def node_roles(graph, craft_model) -> dict:
    """which rasp operation each compiled head and mlp implements.

    walks craft_model.blocks with the same layer rule as InterpBench's build_tracr_circuits
    (a new layer at every attention block, and at an mlp that follows an mlp). InterpBench maps
    each tracr head / mlp to the same position in the siit model, so "a1.2" here is the node
    "a1.2" in edges.pkl. rasp: every graph node with its expression type, children and, for a
    selector, the comparison; map and sequence-map functions are lambdas, read them in the case file.
    """
    from tracr.compiler import nodes as tn
    from tracr.craft.transformers import MLP, AttentionHead, MultiAttentionHead
    from tracr.rasp import rasp

    ras = {}
    for label, d in graph.nodes(data=True):
        e = d[tn.EXPR]
        r = {"type": type(e).__name__, "children": [c.label for c in e.children]}
        if isinstance(e, rasp.Select):
            pr = e.predicate
            r["predicate"] = getattr(pr, "name", None) or getattr(pr, "__name__", str(pr))
        try:
            r["encoding"] = rasp.get_encoding(e).name
        except Exception:
            pass
        if isinstance(e, rasp.Aggregate):
            r["default"] = str(e.default)
        if isinstance(e, rasp.Map) and hasattr(e, "f"):
            r["f"] = getattr(e.f, "__name__", "")
        if tn.VALUE_SET in d:
            vs = sorted(map(str, d[tn.VALUE_SET]))
            r["value_set"] = vs[:20] + (["..."] if len(vs) > 20 else [])
        ras[label] = r
    ll, layer, last = {}, -1, "mlp"
    for block in craft_model.blocks:
        if isinstance(block, (MultiAttentionHead, AttentionHead)):
            layer += 1
            last = "attn"
            heads = block.sub_blocks if isinstance(block, MultiAttentionHead) else [block]
            for i, h in enumerate(heads):
                ll[f"a{layer}.{i}"] = {"writes": _labels([h.w_ov.output_space]),
                                       "query": _labels([h.w_qk.left_space]), "key": _labels([h.w_qk.right_space]),
                                       "value": _labels([h.w_ov.input_space])}
        elif isinstance(block, MLP):
            if last == "mlp":
                layer += 1
            last = "mlp"
            ll[f"m{layer}"] = {"writes": _labels([block.snd.output_space]), "reads": _labels([block.fst.input_space])}
    return {"rasp": ras, "ll": ll}


def export_case(case_id: str, n: int) -> dict:
    from tracr.compiler import compiling
    from tracr.rasp.rasp import RASPExpr

    mod = importlib.import_module(f"circuits_benchmark.benchmark.cases.case_{case_id}")
    case = getattr(mod, f"Case{case_id}")()
    RASPExpr._ids = itertools.count(1)  # as in get_tracr_output, for reproducible labels
    program = case.get_program()
    vocab = case.get_vocab()
    max_len = case.get_max_seq_len()
    out = compiling.compile_rasp_to_model(
        program, vocab=vocab, max_seq_len=max_len - 1,
        compiler_bos=BOS, compiler_pad=PAD, causal=case.supports_causal_masking(),
    )
    model = out.model  # TracrOutput(model, graph, craft_model) in the FlyingPumba fork
    enc = model.input_encoder.encoding_map
    input_encoding = {_key(k): int(v) for k, v in enc.items()}
    if len(input_encoding) != len(enc):
        raise ValueError(f"case {case_id}: input tokens collide as strings")
    categorical = hasattr(model.output_encoder, "encoding_map")
    if categorical:
        oenc = model.output_encoder.encoding_map
        labels = [None] * len(oenc)
        for k, v in oenc.items():
            labels[v] = _key(k)
        if len(set(labels)) != len(labels):
            raise ValueError(f"case {case_id}: output labels collide as strings")
    else:
        oenc, labels = None, None

    vals = sorted(list(vocab))
    try:
        nodes = node_roles(out.graph, out.craft_model)
    except Exception as e:  # the export itself does not depend on this
        nodes = {"rasp": None, "ll": {"error": f"{type(e).__name__}: {e}"}}

    def dataset(seed: int) -> dict:
        random.seed(seed)
        np.random.seed(seed)
        inputs, targets, rasp_agree = [], [], []
        for _ in range(n):
            sample = np.random.choice(vals, size=max_len - 1).tolist()
            dec = model.apply([BOS] + sample).decoded  # position 0 is BOS
            ref = program(sample)
            inputs.append([enc[BOS]] + [enc[x] for x in sample])
            if categorical:
                # interpbench sets the bos target to class 0; it is not scored here
                targets.append([0] + [int(oenc[d]) if d in oenc else -1 for d in dec[1:]])
                rasp_agree.append(all(a == b for a, b in zip(dec[1:], ref) if b is not None))
            else:
                targets.append([0.0] + [float(d) for d in dec[1:]])
                rasp_agree.append(all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(dec[1:], ref) if b is not None))
        return {"seed": seed, "inputs": inputs, "targets": targets,
                "tracr_matches_rasp": float(np.mean(rasp_agree))}

    return {
        "case": case_id,
        "task_description": case.get_task_description(),
        "max_seq_len": max_len,
        "causal": bool(case.supports_causal_masking()),
        "bos": BOS,
        "pad": PAD,
        "vocab": [_key(v) for v in vals],
        "input_encoding": input_encoding,
        "categorical": categorical,
        "output_labels": labels,
        "rasp_nodes": nodes["rasp"],
        "node_roles": nodes["ll"],
        "clean": dataset(42),
        "corrupt": dataset(43),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ib", required=True, help="path to a checkout of github.com/FlyingPumba/InterpBench")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/tracr")
    a = ap.parse_args()
    ib = Path(a.ib).resolve()
    sys.path.insert(0, str(ib))
    _install_stub()
    import tracr

    commits = {"interpbench": _git_head(ib), "tracr": _git_head(Path(tracr.__file__).resolve().parents[1])}
    print("commits", commits, flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    failed = []
    for c in [c for c in a.cases.split(",") if c]:
        t0 = time.perf_counter()
        try:
            ex = export_case(c, a.n)
        except Exception as e:  # keep going; one case's program may not compile
            failed.append(c)
            print(c, "FAILED", f"{type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        ex["commits"] = commits
        p = Path(a.out) / f"case_{c}.json"
        if p.exists():
            prev = json.loads(p.read_text()).get("commits", {}).get("interpbench")
            if prev and prev != commits["interpbench"]:
                keep = p.with_name(f"case_{c}.ib-{prev[:7]}.json")
                p.rename(keep)
                print(c, "kept the export from another interpbench commit as", keep)
        p.write_text(json.dumps(ex))
        print(c, ex["task_description"], "| categorical", ex["categorical"], "| vocab", len(ex["input_encoding"]),
              "| out", len(ex["output_labels"] or [1]), "| tracr==rasp", ex["clean"]["tracr_matches_rasp"],
              f"| {time.perf_counter() - t0:.1f} s ->", p, flush=True)
    print("failed:", ",".join(failed) or "none")


if __name__ == "__main__":
    main()
