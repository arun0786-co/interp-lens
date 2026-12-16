# plan

this is idea 1 from ideas.txt ("interpretability engine"), ranked 7 of 8 in the
idea review. the review's verdict: the tool exists in pieces (NNsight/NDIF,
Neuronpedia, PatchLens, LM Transparency Tool); the only open research question
is a scored human study, and the tool is only worth building as a thin front end
that idea 6 (vlm "where did it look", the lookmap repo) can reuse.

## hypotheses

- H1 (main, pre-registered): on InterpBench tasks, participants using the ui
  submit a circuit faster than with a notebook, at equal or better node f1.
- H2: participants with either tool reach lower node f1 than EAP/ACDC run with
  default thresholds, but name component roles that the automated methods cannot.
- H3: an llm agent given the same notebook helpers reaches lower f1 than people
  with the notebook (local model only; no paid apis).

## first experiment (done, cpu, see results.md)

before recruiting anyone: does plain single-component ablation ranking already
solve the tasks? if it does, "find the circuit" is too easy and the study
measures how fast people read off a sorted list.

- gpt-2 small, 100 ioi prompts: does the macro view show the heads Wang et al.
  named? (sanity check of the tool, not a finding)
- InterpBench ioi: rank all 30 components by |mean metric change| under zero and
  resample ablation, compare the top 4 to the 4 ground-truth nodes.

result: precision@4 = 1.0 and auroc = 1.0 for both ablation types on InterpBench
ioi. so on this case, at node level, the first half of the kill criterion holds.

## kill criterion

from the review, unchanged:
- if automated EAP/ACDC (or simpler ablation scoring) recovers the InterpBench
  circuits at higher f1 in seconds, and people in both conditions mostly
  reproduce what the ablation scores say, the "people find circuits faster"
  question is moot. reframe to interpretation (naming what components do) or drop.
- drop the study if ui vs notebook differs by less than about 20% in time at
  n=16 with no f1 gain.

status after the pilot: triggered for the ioi case at node level. not yet tested
on (a) edge-level scoring, (b) the tracr-derived cases, where heads can be
redundant and single-node ablation may miss them, (c) a version of the task with
a hidden k (people are not told how many nodes the circuit has). the next step is
to run the same ranking on 4-6 more InterpBench cases. if it is near-perfect on
all of them, switch the study task to role naming (see study.md, "fallback task").

update 2026-12-06 (pilot, Ada cpu, docs/results.md "tracr cases"): ran on tracr
cases 3, 4, 13, 21, 2, 97 and ioi. with k known, single-node ranking reaches
node f1 1.0 on every case. with k hidden, the best simple cut stays below 1.0
only on 2 (0.75) and 97 (0.91). EAP is worse than the ranking at node level and
reaches edge f1 0.00-0.88. so the main study task is now role naming, with
hidden-k finding on 2 and 97 as a secondary task. case 13 is excluded until its
loaded model matches its targets.

update 2026-12-07: case 13 fixed (its weights match the june 2024 program,
InterpBench 8c785c4; accuracy 1.000; does not qualify). all 84 tracr cases
were tried: 81 export, 76 new ones ranked. with k known, 6 qualify (25, 58,
103, 111, 113, 130); with k hidden, 12 more qualify. node finding is
therefore possible again as a study task; the choice between it and role
naming (rubric in docs/rubric.md) is open.

## deliberately out of scope

- "any model" support, hooks into arbitrary hf models, vlms in this repo.
- a micro (neuron / sae feature) zoom level. Neuronpedia and Gemma Scope cover it.
- a remote gpu link. NNsight/NDIF already is that.
- a new server protocol, auth, multi-user.
- svelte/d3 build step. the page is plain js.
- training sae's or new circuits.

## links

- ideas.txt idea 1 and idea 6 (a private list of project ideas).
- review merge "1 + 6": build the ui only as a front end over idea 6's backend.
- lookmap (idea 6 repo, not present yet): the `vlm-evidence` view in
  `src/interp_lens/views.py` is the hook. contract: `lookmap.ui_backend()` returns
  an object with `evidence(image_path, question, answer)` and
  `ablate(image_path, question, cells)`.
- PASR `evidence.py` (cell masks, log-odds, ridge effects) and GATM's qwen3-vl
  wrappers would back that view; not touched here.
- durable-faults: the append-only ledger idea is reused for the intervention log
  (no code shared).
- study design: docs/study.md.
