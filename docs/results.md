# results

all numbers here are **pilot** numbers from one machine (apple silicon, cpu
only, torch 2.15.0), 2026-12-05.

## tests

```
.venv/bin/python -m pytest -q
18 passed
```

what they check:
- clean logits of the minimal transformer equal hf `GPT2LMHeadModel` on a tiny
  random gpt-2 (atol 1e-4).
- zero-ablating a head equals hf gpt-2 with a torch forward pre-hook that zeros
  that head's slice of the `c_proj` input (3 layer/head pairs), and zeroing an
  mlp equals a forward hook that zeros the mlp output.
- patching one head's z from another prompt equals the same pre-hook writing that slice.
- batched scales equal single runs; attention patterns are causal and sum to 1.
- engine: every macro cell equals a separate run with that one ablation; head
  view "after" equals a run with that scale; a by-hand recomputation of the last
  layer with one head's output subtracted matches the ablated logits.
- server: `/`, `/api/info`, `/api/run`, `/api/macro`, `/api/head`, errors
  (404 unknown model, 400 out of range, 422 bad kind, 501 vlm view without
  lookmap) and that each query is written to the log.

## ui render

`docs/img/ui-gpt2.png` and `docs/img/ui-interpbench-ioi.png`, rendered with
headless chrome (`--headless=new --virtual-time-budget=15000`) against the live
server. looked at both. macro grid, head view and top-5 tables render; a full
macro query on gpt-2 small (156 ablations) took 0.8-1.5 s through the server
(read off by hand, not logged; the in-process median is 0.62 s, see below).

## InterpBench ioi input format

the model predicted the repeated name (wrong) on plain prompts. reading the
iit code (`iit/tasks/ioi/ioi_dataset_tl.py`, `IOIDatasetWrapper`) shows prompts
are bos-prefixed, left-padded with `<|endoftext|>` to the longest template, and
the final IO token is dropped. sweep of total input length on 60 BABA prompts
(the pilot's prompt generator, seed 0), top-1 = IO accuracy
(`scripts/pad_sweep.py`, `results/pad_sweep.json`):

| total length | 20 | 21 | 22 | 23 | **24** | 25 | 26 | 27 | 28 |
|---|---|---|---|---|---|---|---|---|---|
| acc | 0.05 | 0.13 | 0.17 | 0.30 | **1.00** | 0.32 | 0.28 | 0.07 | 0.03 |

at length 20, 3 of the 60 prompts are too long and are skipped. the first
version of this table came from an unsaved ad hoc sweep with different per-length
values; the script above replaces it. the conclusion (1.00 at 24, at most 0.32
elsewhere) is the same.

so the loader pads to 24. the model has learned absolute positions.

## pilot: single-component ablation on ioi (`scripts/pilot_ioi.py`)

```
.venv/bin/python scripts/pilot_ioi.py --n 100 --out results/pilot_ioi.json
# wall about 2 min 50 s, cpu (wall_seconds in the json: 158 s gpt-2, 11 s InterpBench, model loads included)
```

100 prompts from the 15 BABA templates in the iit repo, seed 0. metric = logit
of IO minus logit of S at the last position. for each prompt, every head and
mlp is ablated alone, two ways: zero, and resample (activation from a prompt
with the same template and nouns but 2 new names). numbers are the mean change
in the metric over the 100 prompts. full table in `results/pilot_ioi.json`.

rerun check: `scripts/pilot_ioi.py --n 100 --models interpbench-ioi` was rerun
later the same day and reproduced every InterpBench score, rank, precision and
auroc in the json exactly; only the timings differed (the machine was busy).

### gpt-2 small (sanity check of the macro view)

clean: mean logit diff 4.11, top-1 is IO on 90/100. macro query median 0.62 s.

| | zero ablation | resample ablation |
|---|---|---|
| 10 most negative | m0 -5.38, a0.10 -3.22, a8.6 -2.09, a8.10 -1.40, a7.9 -1.12, m5 -0.86, a1.3 -0.77, m4 -0.69, a9.9 -0.69, a1.5 -0.66 | m0 -2.95, a9.9 -1.06, a10.0 -0.58, a8.10 -0.51, a4.11 -0.42, a7.9 -0.35, m4 -0.33, a4.7 -0.31, a9.7 -0.31, m10 -0.31 |
| 5 most positive | a10.7 1.83, m8 1.12, a5.1 1.12, a11.10 1.05, a8.3 0.84 | a10.7 1.58, a11.10 0.98, a11.2 0.41, a9.4 0.18, a8.3 0.16 |

against the heads Wang et al. 2022 name (https://arxiv.org/abs/2211.00593,
read from the ar5iv html: name movers 9.6, 9.9, 10.0; negative name movers
10.7, 11.10; s-inhibition 7.3, 7.9, 8.6, 8.10):
- both negative name movers are the top 2 positive heads under both ablations.
- resample: name movers 9.9 and 10.0 in the 10 most negative; 9.6 is not
  (-0.16). zero: only 9.9; 9.6 goes the wrong way (+0.61), likely backup name
  movers compensating under zero ablation, which Wang et al. also describe.
- s-inhibition: 7.9, 8.6, 8.10 in the zero top 10; 7.9 and 8.10 in the resample top 10.
- the largest single effects are m0 and layer-0 heads, which every method
  flags but which are not in Wang et al.'s circuit classes as "the" mechanism.

read: the tool shows the expected heads, with the usual caveat that zero
ablation is a blunt instrument. this is a check of the tool, not a finding.

### InterpBench ioi (does ranking alone find the circuit?)

ground truth from `ioi/edges.pkl`: nodes m0, a1.1, a2.1, a4.1 (30 components in total).
clean: mean logit diff 31.2, top-1 is IO on 100/100. macro query median 0.037 s.

| | zero ablation | resample ablation |
|---|---|---|
| top 4 by \|change\| | a2.1 -56.4, a1.1 -36.5, m0 -31.8, a4.1 -27.7 | a2.1 -56.9, m0 -31.2, a4.1 -29.3, a1.1 -27.1 |
| 5th | m5 -12.7 | a0.0 -11.9 |
| precision@4 | 1.00 | 1.00 |
| auroc (\|change\| vs ground truth) | 1.00 | 1.00 |

the gap between the 4th ground-truth node and the best non-circuit node is more
than 2x in both cases. the zero-ablation macro queries for all 100 prompts took about 4 s (median 0.037 s each); the whole InterpBench part of the script, including loading, took 11 s.

read: on this case, at node level, single-node ablation ranking already
recovers the circuit exactly. a person with either the ui or a notebook only
needs to read the sorted list. this triggers the first half of the review's
kill criterion for the ioi case, so ioi cannot be a study task as-is (it can
be the warm-up). caveats: one case, node level only, and the ranking used the
known k=4 for precision@4 (auroc does not).

## did not run, and why

- **ACDC / EAP baselines**: not implemented. they need gradients (EAP) or a
  graph-level patching loop (ACDC); the forward here is `no_grad`. next step,
  probably via the InterpBench / auto-circuit code in a separate env.
- **tracr-derived InterpBench cases**: not loaded. they use their own small
  vocabularies and some are attention-only; the loader raises
  `NotImplementedError` for non-gpt2 tokenizers. each case is about 30 KB, so
  it is a code gap, not a download one.
- **llm agent baseline**: not run; needs the notebook helpers and a fixed local model.
- **nnsight**: not used (see README). no remote or mps runs; nothing here was heavy.
- **human study**: not run; needs irb approval first (docs/study.md).
- **lookmap vlm view**: hook only. lookmap does not exist in ~/RESEARCH yet.

## downloads

data/ holds 565 MB: gpt-2 small safetensors 548 MB + tokenizer/config, and the
InterpBench ioi case (42 MB). this is about 13% over the ~500 MB per-repo budget,
because the official gpt-2 small weights alone are 548 MB.
