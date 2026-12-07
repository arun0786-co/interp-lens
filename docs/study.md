# study design (pre-registration draft)

status: draft. no human data has been collected. **irb approval (or a written
exempt determination) is required before any session, including the pilot.**
register this document (e.g. on osf) before the first main-study session; any
change after that goes in a dated "deviations" section at the end.

## question

on transformers whose circuit is known, does an interactive ablation ui (this
repo) let people find the circuit faster than a code notebook with the same
operations, at equal or better accuracy? how do both compare with automated
circuit discovery and with an llm agent?

## design

within-subject crossover. each participant does 4 tasks, 2 with the ui and 2
with the notebook, in blocks (2 tasks in one condition, then 2 in the other).

conditions:
- **ui**: this repo's page. macro grid and head view, ablate, scale, pin. ground
  truth hidden. one zoom level is enough; the micro level is not built.
- **notebook**: jupyter with the same model and these helpers only:
  `run(prompt, interventions)`, `macro(prompt, interventions)`,
  `head(prompt, layer, head, scale)`, `plot_pattern(...)`. they call the same
  `interp_lens.engine.Engine`, so both conditions have exactly the same
  operations and numbers; only the interface differs.

baselines (no participants; same tasks, same answer format):
- **EAP** (Syed et al. 2023, https://arxiv.org/abs/2310.10348) and **ACDC**
  (Conmy et al. 2023, https://arxiv.org/abs/2304.14997), with their default
  thresholds and with the best threshold in hindsight (reported separately).
  EAP is implemented (`src/interp_lens/circuits.py`); pilot edge f1 at the true k
  is 0.00-0.88 on the 7 cases checked, below single-node ranking at node level.
  ACDC is not run yet.
- **single-node ablation ranking**: sort components by |mean metric change| and
  cut at the largest gap. this is what the macro view shows, so it is the floor
  a participant should beat.
- **llm agent**: a local model (no paid apis) given the notebook helpers as tools
  and the same time and call budget. which model is fixed in the pilot.

## tasks

4 InterpBench models (Gupta et al. 2024, https://arxiv.org/abs/2407.14494).
selection rule, fixed before the pilot: cases where single-node ablation ranking
does **not** reach node f1 = 1.0.

status of the rule (pilot numbers, docs/results.md, "tracr cases"): checked on
ioi and tracr cases 3, 4, 13, 21, 2, 97. with k known, **no case qualifies**:
zero or resample ranking reaches f1 1.0 on all of them. case 13 was fixed on
2026-12-07 (weights match the june 2024 program; accuracy 1.000) and does not
qualify either.

update 2026-12-07 (docs/results.md, "all other tracr cases"): on the 76 other
tracr cases that load, **6 qualify with k known**: 25, 58, 103, 111, 113, 130
(best known-k f1 0.67-0.90; 3 of them miss exactly one node). so the rule can
now fill the 4 node-finding tasks. which tasks to use is not decided yet: role
naming is already the main task below, and switching back would change the
pre-registration draft (decide before the pilot).

each task gives: the model, 3 example prompts with the target behaviour, and a
metric. the answer is a set of nodes (heads and mlps), optionally edges.

### hidden-k variant

participants are not told how many nodes the circuit has, and must decide where
the circuit ends. the matching automated floor is a cut of the single-node
ranking without k: the best of {zero, resample} ablation x {largest gap,
largest gap in log |score|} (`rank_cases.py`, `study_eligible_hidden_k`; using
the best of four cuts makes the floor generous on purpose). a case qualifies
for the hidden-k variant if that floor stays below f1 1.0.

pilot result (7 hand-picked cases): only cases 2 (reverse, floor 0.75) and 97
(scale by max, floor 0.91) qualify. on the 76 other cases, 12 more qualify:
25, 45, 56, 58, 67, 71, 82, 93, 103, 111, 113, 130 (docs/results.md). that is 2 of the 4 tasks needed, and the margin on 97 is one node.
so hidden-k node finding is kept as a **secondary** task on 2 and 97, not as the
main outcome. ioi stays the warm-up (it is solved by the ranking).

### main task: role naming (fallback, now in use)

because node finding is moot with k known and nearly moot without it, the main
task switches to the fallback written into this plan before any data:

- participants get the circuit nodes (ground truth from `edges.pkl`, q/k/v
  promoted to heads) and the tool, and write one short role per node, e.g.
  "copies the next token to this position" or "compares a token with its
  neighbour".
- ground truth roles come from the tracr cases themselves: InterpBench trains
  each node to implement one RASP operation of the case's program
  (`circuits_benchmark/benchmark/cases/case_<id>.py`), so each node has a
  written-down role. for ioi, the roles of the InterpBench high-level model.
- scoring: two raters, blind to condition, mark each role 0 (wrong), 1 (partly:
  right kind of operation, wrong operand or position) or 2 (right), against a
  rubric written from the RASP program before the pilot. rubric, tie rules,
  rater sheet and agreement plan: docs/rubric.md (cases 2, 97, 21, 4; written
  2026-12-07). agreement reported as
  weighted kappa; disagreements settled by discussion, logged.
- primary measures for this task: time to submit (same 25 min cap) and mean role
  score per node. node f1 is not a measure here (nodes are given).
- candidate cases: 2, 97, 21 and 4 (more than 2 nodes, a mix of attention and
  mlp roles, clean accuracy >= 0.999). 3 has only 2 nodes. 13 (4 nodes) works
  since 2026-12-07 and could replace one of them; its program is the june 2024
  version (InterpBench 8c785c4), not the current case file. case 21's
  `edges.pkl` omits one node of its program (a1.0), so 21 has 4 scored nodes.
- automated methods (ablation ranking, EAP, ACDC) do not produce roles, so the
  baselines for this task are the llm agent only.

## counterbalancing

task order uses a 4x4 williams latin square (each task follows each other task
once, so first-order carryover is balanced):

| row | position 1 | 2 | 3 | 4 |
|-----|-----------|---|---|---|
| R1  | T1 | T2 | T4 | T3 |
| R2  | T2 | T3 | T1 | T4 |
| R3  | T3 | T4 | T2 | T1 |
| R4  | T4 | T1 | T3 | T2 |

crossed with condition order: positions 1-2 ui and 3-4 notebook (order U), or
the reverse (order N). that gives 8 sequences (R1U, R1N, ..., R4N). each task
appears in each condition in 4 of the 8 sequences. assign participants to
sequences in a pre-generated random order of blocks of 8, so n=16 gives 2 per
sequence and n=24 gives 3.

## measures

primary
- **time to submit** per task, capped at 25 minutes (cap set in the pilot).
  a capped task counts as 25 min and its partial answer is scored.
- **node f1** against ground truth. InterpBench trains at head level, so any
  q/k/v-level finding is promoted to its head before scoring (InterpBench
  model card on hugging face).

secondary
- edge f1 (only if participants give edges).
- number of interventions and distinct components touched (from the
  append-only log, `src/interp_lens/log.py`; the notebook helpers log the same way).
- nasa-tlx short form after each condition; self-rated confidence per task.
- free-text role description per node, scored later by two raters blind to condition.

## analysis (pre-specified)

- H1: mixed model on log(time), fixed effects condition, position (1-4),
  random intercepts for participant and task. one-sided test for ui < notebook.
  f1 non-inferiority: ui f1 is not lower than notebook by more than 0.1
  (mixed model on f1, same structure).
- report the effect as the ratio of geometric mean times with a 95% ci.
- baselines are reported descriptively next to the human f1 and time
  distributions; no test against them.
- exclusions: a participant who fails the warm-up task (find a planted ablation
  effect in a 2-layer model) is excluded, decided before seeing main-task data.
- no sample size calculation is claimed yet. the 4-person pilot estimates the
  within-subject sd of log(time); n is then set for 80% power at a 20% time
  difference, bounded to 16-32 by recruiting reality.

## pilot (4 people, not part of the main sample)

purpose: set the time cap, check the tasks are neither trivial nor impossible,
fix the llm agent and the warm-up, test the logging. success: median node f1
between 0.4 and 0.9 in both conditions, no task where everyone hits the cap.
if both conditions sit above 0.9, tasks are too easy; pick harder cases.

## kill criterion

- if the automated baselines (or the single-node ranking) reach higher f1 than
  people within seconds on the selected tasks, and people mostly reproduce the
  macro-view ranking, drop "finding" as the outcome and switch to the fallback task.
  status (pilot, 2026-12-06): triggered for node finding with known k on all 7
  cases checked; the study now uses role naming as the main task (see tasks).
- drop the study if the pilot suggests a ui vs notebook time difference below
  about 20% with no f1 gain at n=16.

## fallback task (if finding is moot)

now the main task; see "main task: role naming" under tasks. it measures
interpretation, which automated discovery does not produce.

## participants and ethics

- 16-24 graduate students who know basic transformers, recruited inside the
  department; no course credit tied to performance.
- informed consent; the log stores a session code, not a name. screen
  recordings only with separate consent.
- irb submission must include: consent form, the log schema, data retention,
  and that no model output is shown that could be harmful (the tasks are toy).

## threats

- learning effects across tasks (mitigated by the williams square and the
  warm-up), tool familiarity (participants know jupyter better; give a 10-minute
  ui tutorial and an equal notebook refresher), small n, synthetic circuits that
  may not transfer to real models (report as a limit).
