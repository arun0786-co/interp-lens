# role-naming rubric (cases 2, 97, 21, 4)

status: draft, written 2026-12-07 from the RASP programs, before any pilot. it
belongs to the main task in docs/study.md ("main task: role naming"). change it
only before the first pilot session; after that, changes go in the deviations
section of docs/study.md.

## where the ground truth comes from

- programs: InterpBench at 220791e, `circuits_benchmark/benchmark/cases/case_<id>.py`
  and the helpers in `common_programs.py` (`make_reverse`, `make_length`,
  `make_unique_token_extractor`, `make_pair_balance`, `make_frac_prevs`) and
  `cases/case_98.py` (`make_max_element`, used by 97).
- node to operation: `scripts/export_tracr.py` writes `node_roles` and
  `rasp_nodes` into `data/tracr/case_<id>.json` (Ada job 118963). it walks the
  compiled tracr model with the same layer rule as InterpBench's
  `build_tracr_circuits`, and InterpBench maps each tracr head and mlp to the
  same position in the trained (siit) model, so "a3.0" below is the node a3.0
  that participants see.
- every node in the tables is in the case's `edges.pkl`, except a1.0 of case 21
  (see there).

tracr compiles `SelectorWidth` (count how many positions a selector picks) into
one attention head plus the mlp right after it: the head attends to BOS and to
the selected positions, so its output at BOS is 1/(count+1), and the mlp turns
that into the integer count. several nodes below are one half of that pair.
an `Aggregate` with a selector that picks one position is a head that copies a
value from that position; with a selector that picks many it averages.

## scoring rules (all cases)

each participant writes one short role per node. a rater gives each role:

- **2 (right)**: names the operation the node performs and what it acts on,
  as in the "2" column. other wording is fine if the meaning is the same.
- **1 (partly)**: the right kind of operation (copies from another position,
  counts, compares, arithmetic on a value, ...) but a wrong or missing operand,
  position or constant, as in the "1" column.
- **0 (wrong)**: a different kind of operation, a role that belongs to another
  node, only a location ("layer 3 head"), only an effect size ("ablating it
  breaks the output"), "don't know", or empty.

tie rules, fixed now:

1. score the role as written, not the participant's notes, plots or later answers.
2. a role that describes the whole task ("reverses the sequence") gets 0 on
   every node except the output node, where it gets 1 at most.
3. a role that merges two nodes' operations into one node (for example
   "computes n - i - 1" for case 2 m1, which computes n - i) gets 1.
4. naming the right input but the wrong comparison (for example "<" for "<=")
   gets 1.
5. extra claims that are wrong do not lower a 2 to a 1 unless they contradict
   the operation (for example "copies the max token" for a head that averages).
6. raters do not look at the model or run anything; they score against this file.

## case 2: reverse (4x4, bidirectional, letters a-z, inputs of 9 letters after BOS)

program: `length = SelectorWidth(Select(tokens, tokens, TRUE))`,
`opp_idx = length - indices`, `opp_idx-1 = opp_idx - 1`,
`reverse = Aggregate(Select(indices, opp_idx-1, EQ), tokens)`.

| node | rasp operation | 2 (right) | 1 (partly) |
|---|---|---|---|
| a0.0 | attention half of `length` (selector width, select all) | attends to every position / BOS so its output encodes the sequence length (1/(n+1)) | attends uniformly or to BOS, no link to length; or "counts tokens" with no mention of attention |
| m0 | mlp half of `length` | turns the attention signal into the sequence length n | "computes a count" or "computes something about position" without length |
| m1 | `opp_idx = length - indices` | computes n - i (length minus position) at each position | any position arithmetic that is not n - i (n - i - 1, i - n, "mirror index"); rule 3 |
| m2 | `opp_idx - 1` | subtracts 1 from the previous index, giving n - i - 1 (the mirror position) | "computes the target position" without the -1 step, or adds/subtracts a wrong constant |
| a3.0 | `reverse`: query n - i - 1, key position, copies the token | at position i, attends to position n - 1 - i and copies its token | copies a token from another position but the position is wrong or not given; or "reverses the sequence" (rule 2) |

## case 97: scale by max (3x4, bidirectional, integers 0-10)

program: `u = tokens + indices * 1e-14` (break ties), `length` as in case 2,
`leq_count = SelectorWidth(Select(u, u, LEQ))` (how many positions hold a
value <= this one), `max_element = Aggregate(Select(leq_count, length, EQ), tokens)`
(the token at the position whose count equals the length, i.e. the max),
`scale_by_max = tokens / max_element` (0 if the max is 0). output classes are
the possible ratios.

| node | rasp operation | 2 (right) | 1 (partly) |
|---|---|---|---|
| a0.0 | attention half of `length` | attends to all positions / BOS to get the sequence length | attends uniformly or to BOS, no link to length |
| m0 | mlp half of `length`, and `u = token + tiny * index` | computes the length, or makes tie-broken token values (either one gives 2; both is better but not required) | "processes tokens" or "computes a count" with no operand |
| a1.0 | attention half of `leq_count` (selector width, `u[k] <= u[q]`) | attends to positions whose value is <= the current token's (to count them) | compares tokens with each other, wrong direction or no counting; or "finds the max" (rule 3) |
| m1 | mlp half of `leq_count` | turns that into the count / rank of the current token among all tokens | "computes a count" without saying of what |
| a2.0 | `max_element`: query length, key leq_count, copies the token | attends to the position holding the largest token (count == length) and copies that token to every position | copies a token from another position but not the max; or attends to the max without saying it copies its value |
| m2 | `scale_by_max = token / max` | divides each token by the maximum | arithmetic on token and max that is not division (subtracts, compares); or "normalizes" with no operand |

## case 21: unique tokens (4x4, causal, letters a-c)

program: `p = (token, index)`, `count = SelectorWidth(Select(p, p, k.token == q.token and k.index <= q.index))`
(how many times this token has appeared up to here, including here),
`first = index if count == 1 else -1`,
`unique = Aggregate(Select(first, indices, EQ), tokens, default=None)`
(position i gets its own token if this is the token's first occurrence, else nothing).

| node | rasp operation | 2 (right) | 1 (partly) |
|---|---|---|---|
| m0 | `p = (token, index)` | combines each token with its position | "reads the token" or "reads the position", not both |
| a1.0 | attention half of `count` | attends to earlier positions with the same token (to count them) | attends to earlier positions, no same-token condition; or attends to same tokens, no "earlier" |
| m1 | mlp half of `count` | turns that into how many times the token has occurred so far | "counts something" without the operand |
| m2 | `first = index if count == 1 else -1` | marks whether this position is the token's first occurrence (keeps the index if so) | "checks the count" with a wrong threshold, or "computes position" without the first-occurrence test |
| a3.0 | `unique`: copies the token where the position is a first occurrence | outputs the token at first occurrences and nothing (default) at repeats | copies a token without the first-occurrence condition; or "deduplicates" (rule 2) |

a1.0 is **not** in case 21's `edges.pkl`: InterpBench's ground truth lists
m0, m1, m2, a3.0 only, although the compiled program has the attention half of
the selector width at a1.0 (node_roles in the export). its node edges also have
a hole there: m0 has no outgoing edge and m1 no incoming one (only embed->m0,
m1->m2, m2->a3.0, embed->a3.0, embed->m2, a3.0->out). in the main task the
participant gets the ground-truth node list, so a1.0 is not asked and case 21
has 4 scored nodes. the rubric row is kept for the pilot (if a participant
names a1.0 on their own, record it, do not score it).

## case 4: pair balance (2x4, causal, tokens a, b, c, "(", ")", numerical output)

program: `bools_open = (token == "(")`, `bools_close = (token == ")")`,
`opens = mean over positions <= i of bools_open`, `closes` the same for ")",
`pair_balance = opens - closes`.

| node | rasp operation | 2 (right) | 1 (partly) |
|---|---|---|---|
| m0 | `bools_open` and `bools_close` | detects whether the token is "(" and whether it is ")" (one of the two is enough for 2) | "detects brackets / special tokens" without saying which, or detects letters |
| a1.0 | `opens`: mean of bools_open over positions 0..i | fraction (or average) of "(" up to and including this position | counts "(" (a count, not a fraction), or averages over all positions, or describes the ")" head's role |
| a1.1 | `closes`: mean of bools_close over positions 0..i | fraction of ")" up to and including this position | counts ")" (not a fraction), or averages over all positions, or describes the "(" head's role |
| m1 | `pair_balance = opens - closes` | subtracts the fraction of ")" from the fraction of "(" | combines the two fractions some other way (sum, ratio, compares them) or "checks balance" (rule 2) |

## scoring sheet

raters get one csv per rater, made from the session logs by someone who is
not a rater: one row per (participant, task, node) with the participant's role
text, condition removed, row order shuffled with a fixed seed, and an item id.
the key (item id -> participant, condition) stays with that person until both
raters are done. template: `docs/rubric_sheet.csv` (its two rows are worked examples of scoring,
remove them before use).

| column | filled by | content |
|---|---|---|
| item_id | export | random id, unique per row |
| case | export | 2, 97, 21 or 4 |
| node | export | e.g. a3.0 |
| role_text | export | the participant's text, verbatim |
| score | rater | 0, 1 or 2 |
| rule | rater | tie rule number used, if any (1-6), else empty |
| note | rater | one line if the call was hard |

agreement and resolution, fixed now:

- report linear-weighted cohen's kappa on all scored items, and per case, with
  a bootstrap 95% ci over participants; also exact agreement in percent.
- raters score 10 pilot items together first (pilot data only, never main data);
  this rubric may be clarified then, before main data, and the change is dated.
- if kappa < 0.6 on the main data, report it and the per-case values; do not
  change the rubric after seeing main-study responses.
- disagreements: the two raters meet, decide one score per item, and log
  item_id, both first scores, final score and a one-line reason. the analysis
  uses the final scores; the first scores are kept for kappa.

not built yet: the export script that makes the blinded csv from the logs.
