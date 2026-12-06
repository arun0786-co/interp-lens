# results

all numbers here are **pilot** numbers. 2026-12-05 sections: one machine (apple
silicon, cpu only, torch 2.15.0). the tracr section: Ada cluster, cpu only, 2026-12-06.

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

## tracr cases, ablation ranking and eap (`scripts/rank_cases.py`, **pilot**)

run on the Ada cluster (cpu only, 4 cores, torch 2.14.1), 2026-12-06. not on the mac.

```
ada-connect submit --push jobs/export_tracr.sh 3,4,13,21,2,97 200      # job 118479, wall 287 s (sacct 00:04:49)
ada-connect submit --push jobs/rank_cases.sh --cases 3,4,13,21,2,97 --ioi --n 200 --out results/rank_cases.json
                                                                         # job 118497, script wall 166.6 s (sacct 00:02:59)
```

`jobs/export_tracr.sh` builds a separate tracr env (jax cpu, dm-haiku, the
FlyingPumba tracr fork at 98f4910, InterpBench at 220791e), compiles each
case's RASP program the way `TracrBenchmarkCase.get_tracr_output` does, and
writes its vocab, output labels and 200 clean (seed 42) and 200 corrupt (seed
43) inputs with the compiled tracr model's outputs as targets. the compiled
tracr model matched the RASP program on every clean input of every case. the
first export (job 118077) failed: the fork's `TracrOutput` has `.model`, not
`.assembled_model`.

per case: the InterpBench siit model is loaded with that vocab; every head and
mlp is zero-ablated or resampled (from the corrupt input with the same index)
alone; EAP (gradient on the clean input, corrupt minus clean activations) scores
every edge; all are scored against `edges.pkl` (q/k/v promoted to the head).
metric: mean log-prob of the target class (categorical), minus mse (numerical),
logit diff for ioi. ioi here uses 200 prompts, so its numbers differ slightly
from the 100-prompt pilot above.

| case | layers x heads | clean acc | k nodes | known-k f1 zero / res | hidden-k gap f1 zero / res | hidden-k log-gap f1 zero / res | eap node f1 (known k) | k edges | eap edge f1 (known k) | eap edge auroc | nodes of top-k eap edges f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 frac of x | 2x4 | 1.000 | 2 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 1.00 | 1.00 | 4 | 0.75 | 0.99 | 0.80 |
| 4 open minus close | 2x4 | 1.000 | 4 | 1.00 / 1.00 | 0.67 / 0.67 | 0.67 / 1.00 | 1.00 | 8 | 0.88 | 0.96 | 1.00 |
| 13 trend | 2x4 | **0.132** | 4 | 1.00 / 1.00 | 0.67 / 0.67 | 1.00 / 1.00 | 1.00 | 6 | 0.83 | 0.99 | 1.00 |
| 21 unique tokens | 4x4 | 0.999 | 4 | 1.00 / 1.00 | 0.40 / 0.40 | 0.35 / 1.00 | 0.25 | 6 | 0.00 | 0.67 | 0.36 |
| 2 reverse | 4x4 | 1.000 | 5 | 1.00 / 0.80 | 0.33 / 0.33 | 0.75 / 0.33 | 0.40 | 9 | 0.56 | 0.93 | 0.80 |
| 97 scale by max | 3x4 | 1.000 | 6 | 0.83 / 1.00 | 0.29 / 0.29 | 0.91 / 0.91 | 0.83 | 11 | 0.64 | 0.88 | 0.91 |
| ioi | 6x4 | 1.000 | 4 | 1.00 / 1.00 | 0.40 / 0.40 | 0.24 / 1.00 | 0.25 | 7 | 0.00 | 0.82 | 0.40 |

known-k f1 is precision at the true number of nodes. hidden-k cuts the sorted
|scores| at the largest drop (gap) or the largest drop in log |score| (log gap).
full rankings, scores and ground-truth ranks are in `results/rank_cases.json`.
per-case time on 4 cores: ablation 0.1-1.7 s and eap 0.03-0.4 s for the tracr
cases; ioi 64 s and 4 s (200 prompts of 24 tokens).

### case 13 is not usable yet

the loaded case 13 model gets 13% of positions right against the exported
targets (chance is about 33%; corrupt set 12%). its clean metric is -76.8, so
the ablation numbers for 13 measure damage to a model that already fails. the
other five tracr cases are at 0.999-1.000, so the loader and vocab path work in
general. in `meta.json`, case 13 is the only one of the six trained for 500
epochs (the others 1000-2000), but case 4 has the same `strict_` style meta
and works, so that alone does not explain it. possible causes: a different
label order or vocab at training time, or an undertrained model.

diagnosis, `ada-connect submit jobs/check_case.sh --case 13` (Ada job 118569,
cpu, a few seconds; it waited about 25 min for a submit slot because other jobs
filled QOSMaxSubmitJobPerUserLimit):

| attention | acc | best label permutation | pred[i] = target[i-1] | pred[i] = target[i+1] |
|---|---|---|---|---|
| bidirectional (as the case says) | 0.132 | 0.779 (swap increasing/decreasing) | 0.724 | 0.440 |
| causal | 0.165 | 0.555 | **0.873** | 0.344 |

with causal attention, the model's output at position i matches the exported
target at i-1 on 87% of positions: it looks like it computes the trend between
the previous token and the current one, not between the current and the next
one as the case file at InterpBench 220791e does. so the weights were most
likely trained against a different version of the case 13 program. not fixed
and not tested further (no combined causal + shift + permutation check); 13
stays excluded from every conclusion below.

### what this does to the study

- **known k (the pre-registered selection rule): no case qualifies.** on all 7
  cases (6 tracr incl. 13, plus ioi), zero or resample ablation reaches node f1
  1.0 at the true k. each one alone misses once: zero gets 0.83 on 97 (a0.0 at
  rank 8), resample gets 0.80 on 2 (m1 at rank 6). a person with the macro view
  who is told k needs only to read the sorted list, as on ioi.
- **hidden k is harder, but a simple cut gets most of the way.** the plain gap
  cut usually keeps only the 1-2 largest nodes (f1 0.29-0.67 on 6 of 7 cases).
  the log-gap cut on resample ablation gives f1 1.0 on 3, 4, 13, 21 and ioi.
  the best of the four cuts stays below 1.0 only on case 2 (0.75) and case 97
  (0.91). so under hidden k, 2 and 97 qualify; 4 are needed.
- **EAP is worse than single-node ablation here, not better.** eap node f1 at
  known k is 0.25 on 21 and ioi, 0.40 on 2; eap edge f1 at known k is 0.00 on 21
  and ioi and at most 0.88 elsewhere. on ioi the top eap edges sit in later
  layers (a4.1->m4, m0->out, m5->out) and the ground-truth a1.1->a2.1 ranks 278
  of 460. this is the linear approximation with a corrupt input that changes
  only names (ioi) or every token (tracr); it is a fair baseline as specified,
  not a tuned one. ACDC is still not run.
- read: "find the nodes" is moot on these cases whenever k is known, and close to
  moot when it is hidden. "find the edges" is not solved by EAP here, but people
  in either condition only ablate nodes, so an edge task would test a feature
  the ui does not have. the role-naming fallback (docs/study.md) becomes the
  main task, with hidden-k node finding on 2 and 97 as a secondary task.

caveats: one seed, 200 inputs, one corrupt distribution per case (uniform
resample for tracr), node level for the ablation ranking, case 13 unresolved.

## did not run, and why

- **ACDC**: not run. EAP is run (above, in `src/interp_lens/circuits.py`,
  checked against first-order patch effects in `tests/test_circuits.py`).
- **tracr cases beyond 3, 4, 13, 21, 2, 97**: not loaded. attention-only cases
  and non-standard positional embeddings still raise `NotImplementedError`.
- **case 13 fix**: diagnosed (job 118569, see above), not fixed.
- **llm agent baseline**: not run; needs the notebook helpers and a fixed local model.
- **nnsight**: not used (see README). no remote or mps runs; nothing here was heavy.
- **human study**: not run; needs irb approval first (docs/study.md).
- **lookmap vlm view**: hook only. lookmap does not exist in ~/RESEARCH yet.

## downloads

data/ holds 565 MB: gpt-2 small safetensors 548 MB + tokenizer/config, and the
InterpBench ioi case (42 MB). this is about 13% over the ~500 MB per-repo budget,
because the official gpt-2 small weights alone are 548 MB.
