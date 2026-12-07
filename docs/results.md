# results

all numbers here are **pilot** numbers. 2026-12-05 sections: one machine (apple
silicon, cpu only, torch 2.15.0). the tracr sections: Ada cluster, cpu only, 2026-12-06
and 2026-12-07.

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

rerun 2026-12-07 after the case 13 fix (below), same command and arguments:
job 118952, script wall 107.7 s (sacct 00:01:54). the json now has the hidden-k
fields (`single_node_best_hidden_k_f1`, `study_eligible_hidden_k`). every number
for 3, 4, 21, 2, 97 and ioi is the same as in job 118497 (only timings differ);
the hidden-k values match the ones computed by hand from the old json. the
table below is from job 118952.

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
| 13 trend (case code at 8c785c4) | 2x4 | 1.000 | 4 | 1.00 / 1.00 | 1.00 / 0.67 | 1.00 / 1.00 | 1.00 | 6 | 0.83 | 0.99 | 1.00 |
| 21 unique tokens | 4x4 | 0.999 | 4 | 1.00 / 1.00 | 0.40 / 0.40 | 0.35 / 1.00 | 0.25 | 6 | 0.00 | 0.67 | 0.36 |
| 2 reverse | 4x4 | 1.000 | 5 | 1.00 / 0.80 | 0.33 / 0.33 | 0.75 / 0.33 | 0.40 | 9 | 0.56 | 0.93 | 0.80 |
| 97 scale by max | 3x4 | 1.000 | 6 | 0.83 / 1.00 | 0.29 / 0.29 | 0.91 / 0.91 | 0.83 | 11 | 0.64 | 0.88 | 0.91 |
| ioi | 6x4 | 1.000 | 4 | 1.00 / 1.00 | 0.40 / 0.40 | 0.24 / 1.00 | 0.25 | 7 | 0.00 | 0.82 | 0.40 |

known-k f1 is precision at the true number of nodes. hidden-k cuts the sorted
|scores| at the largest drop (gap) or the largest drop in log |score| (log gap).
full rankings, scores and ground-truth ranks are in `results/rank_cases.json`.
per-case time on 4 cores: ablation 0.1-1.7 s and eap 0.03-0.4 s for the tracr
cases; ioi 64 s and 4 s (200 prompts of 24 tokens).

### case 13: fixed (weights match the june 2024 program)

before (job 118497): the loaded case 13 model got 13.2% of positions right
against targets exported at InterpBench 220791e (clean metric -76.8). job 118569
(`scripts/check_case.py`) showed that with causal attention its output at i
matched the target at i-1 on 87% of positions, so the program looked wrong.

cause: the case file changed after the weights were made.
- `cybershiptrooper/InterpBench` on hugging face: `13/ll_model.pth` was last
  changed on 2024-06-12 (commit e2134f4e), meta.json too.
- InterpBench git: `bceb41a` "Fix Case 13" (2024-09-09) replaced the program.
  before: `prev = shift_by(1)`, `next = shift_by(-1)`,
  `a = trend(prev, token)`, `b = SequenceMap(token, next)` (with "increasing"
  when next < token), output `a if b == "constant" else b`. after: one
  `shift_by(-1)` and one compare. the ground truth in `13/edges.pkl` (two layer-0
  heads into m0, m0 into m1) has the shape of the old program, not the new one.
- checked the same way for all 84 tracr cases (hf date of `ll_model.pth` vs the
  last InterpBench commit touching `case_<id>.py`): 10 case files changed after
  their weights, but 13 is the only one whose program changed; the others were
  an `is_trivial` flag (11, 20, 26, 29, 33, 35, 36, 37, 2024-09-09) or a
  description (39).

fix: export case 13 with the case code of InterpBench `8c785c4` (2024-06-12, the
last commit before the upload), same tracr fork. that commit's case file
subclasses `BenchmarkCase` (imports torch), so the export stubs that class too.

```
ada-connect submit --push -c 4 jobs/export_tracr.sh 13 200 8c785c4   # job 118950, 15 s; rerun with node roles as 118961, 16 s
```

result: tracr == RASP on 1.0 of inputs; loaded model accuracy 1.000 clean and
1.000 corrupt (was 0.132 / 0.119); clean metric -8e-7 (was -76.8). the
exported node map puts shift_by(1) at a0.0, shift_by(-1) at a0.1, both
compares at m0 and the final combine at m1, which is exactly `edges.pkl`. the
old export is kept on Ada as `data/tracr/case_13.ib-220791e.json`.

with 13 fixed, its numbers (row above) are like the other small cases: known-k
f1 1.0 for both ablations, hidden-k log-gap 1.0. 13 does not qualify under
either rule.

### what this does to the study

- **known k (the pre-registered selection rule): no case qualifies.** on all 7
  cases (6 tracr incl. 13, plus ioi; 13 rechecked after the fix), zero or
  resample ablation reaches node f1 1.0 at the true k. each one alone misses once: zero gets 0.83 on 97 (a0.0 at
  rank 8), resample gets 0.80 on 2 (m1 at rank 6). a person with the macro view
  who is told k needs only to read the sorted list, as on ioi.
- **hidden k is harder, but a simple cut gets most of the way.** the plain gap
  cut usually keeps only the 1-2 largest nodes (f1 0.29-0.67 on 6 of 7 cases).
  the log-gap cut on resample ablation gives f1 1.0 on 3, 4, 13, 21 and ioi.
  (job 118952: `single_node_best_hidden_k_f1` 1.0 on 3, 4, 13, 21, ioi; 0.75 on 2;
  0.91 on 97.)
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
resample for tracr), node level for the ablation ranking. these 7 cases were
picked by hand; the next section runs all the others.

## all other tracr cases (76 more, 2026-12-07, **pilot**)

run on Ada, cpu only (gnode002, 4 cores), same scripts and settings as above
(n=200, seeds 42/43, InterpBench 220791e, tracr fork 98f4910):

```
ada-connect submit -c 4 jobs/export_tracr.sh 3,4,21,2,97,<78 more ids> 200   # job 118963, wall 1797 s (sacct 00:29:58)
ada-connect submit --push -c 4 jobs/rank_cases.sh --cases <76 ids> --n 200 --out results/rank_cases_more.json
                                                                             # job 119015, script wall 316.6 s (sacct 00:05:22)
.venv/bin/python scripts/summarize_ranks.py results/rank_cases_more.json      # full table, one row per case
```

the 78 ids are every numbered folder in the hugging face repo except
3, 4, 13, 21, 2, 97 (84 tracr cases in all, plus ioi and ioi_next_token).
export: 81 of 83 compiled (3, 4, 21, 2, 97 re-exported with the node map; their
inputs and targets are unchanged because the seeds are fixed). 124 and 129
failed: their case files import InterpBench's torch transformer code and bring
their own data sampler. tracr == RASP on 1.0 of inputs everywhere except 39
(0.965); 39 also has its own sampler in InterpBench, which the export does not
use, so its inputs differ from its training data.

ranking: all 76 loaded with the existing loader and have clean accuracy 1.000.
none is attention-only and none uses another positional embedding (the
hugging face `benchmark_cases_metadata.csv` agrees: all 84 tracr cases have
`attn_only` False, `positional_embedding_type` standard, no normalization).
the `NotImplementedError` branches in `loaders.py` are never hit.

circuit sizes: 52 cases have 1 node, 12 have 2, 4 have 3, 5 have 4, 2 have 5,
one (113) has 10. on every 1- and 2-node case the better of zero and resample
ablation gets known-k f1 1.0. zero ablation alone gets known-k f1 0.0 on 26 of
the 52 one-node cases (some other node moves the metric more when zeroed);
resample gets 1.0 on all 52. eap node f1 at known k is 1.0 on 44 of 76.

cases with 3 or more nodes, or that qualify under either rule:

| case | task | LxH | attn | k nodes | known-k f1 zero / res | hidden-k best f1 | eap node f1 (known k) | k edges | eap edge f1 (known k) | qualifies, known k | qualifies, hidden k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | Returns each token multiplied by two and subtracted by | 3x4 | causal | 3 | 0.67 / 1.00 | 1.00 | 1.00 | 5 | 0.80 | no | no |
| 25 | Normalizes token frequencies in a sequence to a range b | 2x4 | bidir | 4 | 0.75 / 0.75 | 0.86 | 0.50 | 7 | 0.43 | **yes** | yes |
| 45 | Doubles the first half of the sequence | 3x4 | bidir | 4 | 0.75 / 1.00 | 0.86 | 0.75 | 8 | 0.75 | no | yes |
| 56 | Sets every third element to zero. | 2x4 | causal | 2 | 0.50 / 1.00 | 0.67 | 1.00 | 4 | 0.75 | no | yes |
| 58 | Mirrors the first half of the sequence to the second ha | 3x4 | bidir | 4 | 0.75 / 0.50 | 0.86 | 0.50 | 8 | 0.38 | **yes** | yes |
| 67 | Multiply each element of the sequence by the length of | 2x4 | bidir | 3 | 0.67 / 1.00 | 0.80 | 1.00 | 6 | 0.50 | no | yes |
| 71 | Divide each element by the length of the sequence | 2x4 | bidir | 3 | 0.67 / 1.00 | 0.80 | 0.67 | 6 | 0.50 | no | yes |
| 82 | Halve the elements in the second half of the sequence. | 4x4 | bidir | 5 | 1.00 / 1.00 | 0.89 | 0.60 | 9 | 0.44 | no | yes |
| 93 | Swaps the nth with the n+1th element if n%2==1. | 3x4 | bidir | 4 | 0.75 / 1.00 | 0.86 | 0.75 | 9 | 0.22 | no | yes |
| 103 | Swap consecutive numbers in a list | 3x4 | bidir | 4 | 0.75 / 0.75 | 0.86 | 0.50 | 9 | 0.56 | **yes** | yes |
| 111 | Returns the last element of the sequence and pads the r | 3x4 | bidir | 5 | 0.80 / 0.60 | 0.67 | 0.60 | 9 | 0.33 | **yes** | yes |
| 113 | Inverts the sequence if it is sorted in ascending order | 7x4 | bidir | 10 | 0.70 / 0.90 | 0.18 | 0.80 | 24 | 0.38 | **yes** | yes |
| 130 | Clips each element to be within a range (make the defau | 3x4 | causal | 3 | 0.33 / 0.67 | 0.80 | 1.00 | 4 | 0.50 | **yes** | yes |

read:
- **known k: 6 cases now qualify** under the pre-registered rule (neither
  ablation reaches f1 1.0): 25, 58, 103, 111, 113, 130. on 25, 58 and 103 the
  best is 0.75 (one of 4 nodes missed), on 111 0.80, 113 0.90, 130 0.67. so the
  "no case qualifies" verdict above held only for the 7 hand-picked cases.
- **hidden k: 12 cases qualify**: 25, 45, 56, 58, 67, 71, 82, 93, 103, 111, 113,
  130 (plus 2 and 97 from above).
- EAP is not a stronger floor on these either: among the 12 hidden-k cases it
  reaches node f1 1.0 at known k on 56, 67 and 130 (on 130 the ablations do
  not), and 0.50-0.80 on the other 9.
- most qualifying cases are bidirectional, and the node the rankings miss is
  often the layer-0 head of a `SelectorWidth` (zero ablation ranks a0.0 10th-13th
  on 45, 58, 93, 103). from `node_roles` in the exports: a0.0 is the attention
  half of `length` on 45, 58, 67, 71, 82, 111, of another selector width on 93
  and 103, and of `hist` on 25 (where a0.1 is the `length` one). its mlp half is
  m0 in every one of them. zeroing a head that only attends to BOS and to all
  positions may change little because the mlp half can still read a near-constant
  signal; not tested.
- 113 ("invert if sorted") has 10 nodes and hidden-k f1 0.18, but uniform random
  inputs are almost never sorted, so the nodes of that branch may hardly move
  the metric on this data; not checked.

caveats: as above (one seed, 200 inputs, uniform resample as corrupt input,
node level). margins are often one node. the selection of study tasks from
these is not made here (see docs/study.md and .bridge/STATUS.md).

## did not run, and why

- **ACDC**: not run. EAP is run (above, in `src/interp_lens/circuits.py`,
  checked against first-order patch effects in `tests/test_circuits.py`).
- **tracr cases 124 and 129**: not exported (their case files import
  InterpBench's torch code and have their own sampler; needs a stub for
  `circuits_benchmark.transformers.hooked_tracr_transformer` and the export to
  call the case's own `sample_data`). 39 is ranked on uniform inputs, not its own sampler.
- **edges.pkl hole in case 21**: a1.0 (attention half of the selector width) is
  missing from the ground truth; reported, not changed (docs/rubric.md).
- **llm agent baseline**: not run; needs the notebook helpers and a fixed local model.
- **nnsight**: not used (see README). no remote or mps runs; nothing here was heavy.
- **human study**: not run; needs irb approval first (docs/study.md).
- **lookmap vlm view**: hook only. lookmap does not exist in ~/RESEARCH yet.

## downloads

data/ holds 565 MB: gpt-2 small safetensors 548 MB + tokenizer/config, and the
InterpBench ioi case (42 MB). this is about 13% over the ~500 MB per-repo budget,
because the official gpt-2 small weights alone are 548 MB.
