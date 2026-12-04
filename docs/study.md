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
- **single-node ablation ranking**: sort components by |mean metric change| and
  cut at the largest gap. this is what the macro view shows, so it is the floor
  a participant should beat.
- **llm agent**: a local model (no paid apis) given the notebook helpers as tools
  and the same time and call budget. which model is fixed in the pilot.

## tasks

4 InterpBench models (Gupta et al. 2024, https://arxiv.org/abs/2407.14494),
for example the ioi model plus 3 tracr-derived cases. the tracr cases are not
wired into the tool yet (they use their own vocabularies), see results.md.
selection rule, fixed before the pilot: cases where single-node ablation ranking
does **not** reach node f1 = 1.0 (the ioi case fails this rule, see results.md).
participants are not told how many nodes the circuit has.

each task gives: the model, 3 example prompts with the target behaviour, and a
metric. the answer is a set of nodes (heads and mlps), optionally edges.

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
- drop the study if the pilot suggests a ui vs notebook time difference below
  about 20% with no f1 gain at n=16.

## fallback task (if finding is moot)

give the circuit nodes and ask participants to say what each one does (e.g.
"duplicate-token detection", "copies the non-repeated name"), scored against
the InterpBench high-level model's node roles. this measures interpretation,
which automated discovery does not produce.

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
