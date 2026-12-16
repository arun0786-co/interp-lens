# interp-lens

a small local tool for ablating parts of a transformer with buttons, plus a
pre-registered design for testing whether that helps people find circuits.

![gpt-2 small, head 9.9 open](docs/img/ui-gpt2.png)

## question

does an interactive ablation ui make people find a correct circuit faster, or
more accurately, than a code notebook, on models where the true circuit is
known? and how do people with either compare to automated circuit discovery
and to an llm agent on the same tasks?

## why it matters

interp tools are judged by demos and by learning or preference studies. nobody
has timed people finding a known circuit with a ui against a notebook. if the
ui does not help, that is worth knowing before anyone builds a bigger one.

## closest prior work

the tool part already exists in pieces. this repo is a thin front end, not a
new engine.

- NNsight and NDIF (Fiotto-Kaufman et al., ICLR 2025), https://arxiv.org/abs/2407.14561 :
  the remote "kernel for model internals". use it for anything remote.
- PatchLens (Lincroft et al., 2026), https://arxiv.org/abs/2611.28487 : browser ui
  for logit lens and activation patching on served models. between-subjects study,
  61 non-experts vs Transformer Explainer; measured knowledge (inconclusive),
  mental demand and prompt authorship, not task speed or circuit finding.
- LM Transparency Tool (Tufanov et al., ACL 2024 demos), https://arxiv.org/abs/2404.07004 :
  information-flow graph with drill-down to heads and ffn neurons.
- Neuronpedia (https://github.com/hijohnnylin/neuronpedia) + circuit-tracer
  (https://github.com/decoderesearch/circuit-tracer): no-code attribution graphs
  with steering and interventions.
- T3-Vis (Li et al., 2021), https://arxiv.org/abs/2108.13587 : live head pruning in a ui.
- Transformer Explainer (Cho et al.), https://arxiv.org/abs/2408.04619 : live gpt-2 in
  the browser; its study is about learning, n=90.
- ELIA (Eidt, Feldhus, EACL 2026 demos), https://arxiv.org/abs/2602.18262 : attribution,
  function vectors and circuit tracing in one app; study on preference and comprehension.
- InterpBench (Gupta et al., NeurIPS 2024 D&B), https://arxiv.org/abs/2407.14494 :
  86 small transformers with known circuits. this is what makes a study scorable.
- Zimmermann et al. (NeurIPS 2021), https://arxiv.org/abs/2106.12447 : the template
  for a controlled human study of an interp aid, and a warning that aids may not help.
- Marks et al. (2025), https://arxiv.org/abs/2503.10965 : blind auditing game, 4 teams.
- ioi circuit in gpt-2 small (Wang et al., 2022), https://arxiv.org/abs/2211.00593 :
  used here as a sanity check for the macro view.
- ACDC (Conmy et al., 2023), https://arxiv.org/abs/2304.14997 and edge attribution
  patching (Syed et al., 2023), https://arxiv.org/abs/2310.10348 : the automated baselines.

## remaining gap

1. no controlled, scored study of ui vs notebook for finding a known circuit
   (time and node/edge f1 on InterpBench).
2. no comparison of people with a ui against ACDC/EAP and an llm agent on the same tasks.
3. (small) one local tool with macro/meso zoom plus ablation; engineering only.

the pilot in docs/results.md already puts pressure on (1): on the InterpBench
ioi model, ranking single components by zero-ablation effect recovers the 4
ground-truth nodes exactly. the same holds on 6 tracr InterpBench cases when the
circuit size is known (pilot, docs/results.md), so the study's main task is now
naming what each node does (rubric: docs/rubric.md). running all 84 tracr cases
later found 6 where the ranking misses a node even with k known, so node
finding is possible again on those. see docs/plan.md and docs/study.md.

## what is here

- `src/interp_lens/model.py` minimal gpt-2 style transformer in plain torch, with
  per-head and per-mlp scales and activation patching. runs openai gpt-2 small
  and InterpBench models (transformerlens weight layout).
- `src/interp_lens/loaders.py` gpt-2 small from `openai-community/gpt2` and any
  gpt2-tokenized InterpBench case from `cybershiptrooper/InterpBench` (the ioi case,
  42 MB). config pickles are read with an allow-list unpickler.
- `src/interp_lens/engine.py` run / macro (every head and mlp zero-ablated, batched)
  / head (attention pattern plus metric before and after scaling).
- `src/interp_lens/server.py` fastapi json api and the page at `/`.
- `src/interp_lens/static/index.html` one page, plain js and svg, no build step.
  macro: layers x heads grid plus an mlp column, colored by the change in logit
  difference. meso: one head's attention pattern with ablate, scale slider, pin.
- `src/interp_lens/log.py` append-only jsonl log of every query, per session (for the study).
- `src/interp_lens/views.py` view registry. the `vlm-evidence` view is a hook for
  the lookmap repo (idea 6); it reports "not installed" until lookmap provides `ui_backend()`.
- `src/interp_lens/circuits.py` single-node ablation ranking, edge attribution
  patching (eap, with gradients) and scoring against InterpBench ground truth.
- `scripts/pilot_ioi.py` the pilot. `scripts/export_tracr.py` (own tracr env)
  exports tracr case vocabularies and datasets; `scripts/rank_cases.py` ranks and
  scores cases; `scripts/check_case.py` diagnoses a case with low accuracy.
- `jobs/` cpu slurm jobs for the Ada cluster, submitted with `ada-connect submit --push`.
- `docs/plan.md`, `docs/study.md`, `docs/results.md`.

nnsight is not used. the models here are small enough that a short forward
pass with explicit per-head scales is simpler and easier to test than hooks. a
remote or larger model should go through nnsight instead of growing this.

## setup

```
uv venv --python 3.12 .venv
uv sync
```

weights download on first use into `data/` (gitignored): gpt-2 small is 548 MB,
the InterpBench ioi case 42 MB.

## run

```
.venv/bin/python -m interp_lens.server --models gpt2,interpbench-ioi --port 8765
# open http://127.0.0.1:8765/  (?model=interpbench-ioi&head=2.1 opens a head directly)
.venv/bin/python -m pytest -q
.venv/bin/python scripts/pilot_ioi.py --n 100 --out results/pilot_ioi.json
```

the InterpBench ioi model only works when inputs are left-padded with
`<|endoftext|>` to 24 tokens; the loader does this (see docs/results.md).

## open problems

anyone is welcome to pick these up.

- the human study in docs/study.md is designed and pre-registered as a draft but has no participants yet. it needs ethics approval and about 4 pilot participants before the main sample.
- automated rankings often miss the layer-0 head of a `SelectorWidth` on tracr cases (zero ablation ranks a0.0 10th to 13th on cases 45, 58, 93 and 103). one untested reading is that its mlp half still reads a near-constant signal after the head is zeroed.
- case 113 has 10 nodes and hidden-k f1 0.18. uniform random inputs are almost never sorted, so the nodes of that branch may hardly move the metric (not checked). a corrupt-input distribution that hits that branch was not tried.

## status

tool works on cpu for gpt-2 small and InterpBench ioi; 32 tests pass (2026-12-13); pilot run
(n=100 prompts). no human data has been collected and none should be until there
is irb approval. see `docs/results.md` for numbers and `docs/plan.md` for next steps.
