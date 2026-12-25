# Extraction Workload Catalog & Acceptance Criteria

The twelve versioned workloads ship in `workloads/`. The other entries are design questions for researchers. Start with `bin/lake workload list` to see what you can run.

---

## 1. Core Principles

1. **One question, one evidence snapshot, one deliverable.** Do not force every project into an 8-section mega-report. Each extraction workload below is independently invocable and can stop at any stage.
2. **Explicit `no_output` / abstention is a first-class result.** There is no extraction quota, no mandatory retro per project, and no requirement to invent benchmarks from routine runs.
3. **Separate responsibilities.** Keep original archives independent of search and extraction. Operators decide when to extract. Readers decide whether a claim is supported.
4. **Time matters twice.** Any decision replay must feed the model *only* what was legitimately visible before the decision — keeping *available somewhere*, *retrievable then*, *included in context*, and *acted on* strictly separate.
5. **Check the output before adopting it.** Use the mechanical checks below, then have a reader verify each claim against the evidence.

---

## 2. Workload catalog

### A. Discovery & Extraction (What the evidence says)

| Workload | Unit → Output | Required Check / Stop Condition |
| --- | --- | --- |
| **Value triage** (`value-triage@1`) | Episode → `investigate`, `no_output` (pass), or `hold` with reason | Test recall on ordinary-looking workers, expensive failures, and a stratified sample of predicted negatives. Never treat unread bytes as "nothing useful." |
| **Event & chronology** | Episode → UTC-ordered observations, turning points, parallel lanes, gaps | Preserve order and clock uncertainty; no causal claim from proximity alone. |
| **Judgment & intervention** | Decision → goal, options, first proposer, approver, relayer, executor, witness, first observable effect | Search both sides of preceding 24h; allow `unknown` credit; never credit relays/delegated briefs as principal speech. |
| **Constraint history** | Rule → origin, authorized scope, edits, survival across restarts/handoffs | Trace actual authority; an agent repeating a rule in a note cannot elevate its owner or scope. |
| **Claims vs. reality** (`claim-audit@1`) | Report → asserted outcome, corresponding test/artifact, observed result, contradiction or gap | Match the same revision & environment; process exit code `0` or agent prose alone is insufficient. |
| **Methods & dead ends** | Attempt → prerequisites, procedure, result, reason for stopping, reopen condition | Distinguish *failed a discriminating test* from *abandoned for time/access/tooling*. |
| **Coordination & cost** (`spend-forensics@1`, `delegation-audit@1`) | Work interval → delays, retries, handoffs, wall time vs. worker time, cost; subagent outcomes & brief defects | Deduplicate counts; separate recorded provider charges from list-price API-equivalent estimates; never treat a worker's own completion message as proof of parent integration. |

### B. Refinement & Generalization (Testing interpretations & persistence)

| Workload | Question | Finish Line |
| --- | --- | --- |
| **Outcome verification** | Did the claimed result actually happen? | Classify `supported`, `contradicted`, `contested`, or `unverified` against target artifact/commit. |
| **Decision replay** | Could an agent have made the right move with only pre-decision evidence? | Sealed pre-decision fixture, acceptable actions, missing-info vs. human-only classification. |
| **Correction follow-through** (`correction-follow-through@2`) | Was a requested fix actually applied at subsequent *independent* opportunities, and did it survive restarts? | Count `eligible`, `observed`, `missed`, `unknown`, `out_of_scope`. **Rule:** quoted repetition or editing a memory doc never proves behavioral application. |
| **Causal review** | What plausibly changed the outcome, and what else changed simultaneously? | Compare alternatives and counterexamples; before/after sequence alone does not prove cause. |
| **Pattern analysis** | Where else did this recur, and where does it *stop* applying? | Group across distinct project families/environments; explicitly seek successes under the opposite condition. |
| **Prior-work comparison** | Was guidance missing, wrong, undiscovered, or unusable? | Compare what existed *then* vs. what is accepted *now* → `equivalent` (link), `amend`, `narrow scope`, `conflict` (owner decision), or `new proposal`. |
| **Intervention design** | What is the smallest durable fix to prevent recurrence? | Prefer deterministic code/hook > retrieval repair > skill > project rule > `no_change`; include a negative control and measurable benefit. |

### C. Independent Deliverables (Choose only what the evidence earns)

| Deliverable | Editorial Question | Target Size / Owner |
| --- | --- | --- |
| **Chronicle** | What happened, in what order, and where are the gaps? | Dated timeline; no causal story required. |
| **Retrospective** (`retro@1`) | What mattered relative to goal, cost, and alternatives? | Concise narrative (`<= 700` words); includes failed interventions. |
| **Project handoff note** (`project-handoff@2`) | What does someone resuming months later need *right now*? | Current verified state, dead ends, reopen conditions (`<= 400` words). |
| **Knowledge article / How-to** (`knowledge-article@2`) | What question can a reader answer or procedure reproduce under stated conditions? | Markdown + edition metadata (owner, applicability, verification method/date, review trigger, supersession). |
| **Skill or papercut proposal** (`skill-proposal@1`) | When should an agent act differently, when should it abstain, and how do we test it? | Trigger, non-trigger, procedure, pitfalls, paired A/B + removal test. |
| **Benchmark lead** (`eval-harvest@2` drafts them) | Can we distinguish correct from plausible-but-wrong cleanly? | Frozen task inputs, independent oracle (never leaked into candidate input), good + plausible-wrong controls, cost/time limits. |
| **Tool / harness issue** (`harness-fix@1`) | Can deterministic code eliminate the need to remember this? | Repro + deterministic code/preflight fix + verification check (`<= 650` words). |
| **Operator steering review** (`operator-review@1`) | Which principal steering habits helped versus triggered churn? | Steering traps, high-leverage moves, next-project adjustments (`<= 600` words). |
| **Explainer / narrative** | What does a human audience need to see and hear? | Cited evidence selection, scene/paragraph refs, media gaps. |

### What a PASS means

Rows with a name such as `retro@1` have a file in `workloads/`. `run_workload.py` checks those answers with code. A PASS is a reason to read the answer, not to accept it.

| Checked by code | Left to a reader |
| --- | --- |
| Every bracketed citation is a turn that exists and was shown in this run. A turn number quoted inside another turn or a saved file does not count as shown. | Whether the cited turn supports the sentence. A wrong number with a real citation passes. |
| Required sections or keys, word limits, and minimum citations. `skill-proposal` rejects an empty or "none found" non-trigger. | Whether the non-trigger is a real near miss, and whether the guidance helps. The paired and removal tests still have to be run. |
| `knowledge-article` metadata is complete, and `verification_date` matches a turn cited under Verification. | Whether that turn is the verification, who the owner is, how far the answer applies, and what it supersedes. |
| `correction-follow-through` counts match the bullets and verdict. Identical descriptions are rejected. Observed and missed opportunities cite an agent turn first. `held` requires at least one eligible opportunity and every one observed. | Whether the agent actually did what was requested, and whether each opportunity was independent. |
| `NO_OUTPUT` is one line with a reason. Each `eval-harvest` candidate supplies a fixture, pass and fail checks, and exact quotes for failure and correct behavior. The same excerpt from the same turn cannot fill both roles. | Whether abstaining was right, what the quotes prove and whether the test distinguishes a real fix. A displayed action can show a command without its result. |

Citations without square brackets, and markdown links such as `[text#1](url)`, are not checked.
Entries in the JSON `evidence_refs` list are always checked, with bare or paired
brackets. JSON drafts with repeated keys, `NaN` or `Infinity` are rejected.
For `value-triage` and `correction-follow-through`, a model response must report
`finish_reason: "stop"`. A missing or unexpected finish reason rejects the draft
even when the text looks complete. These checks apply with or without
[`--review`](guide.md#review-a-correction-or-triage-decision).

For a handoff, each selected session gives priority to its first and last direct human turns and its latest other turn. This keeps a late reversal or result in view even when only the original request repeats the search terms. Workloads with `stratified_arc = true` sample evenly across early, middle, and late direct human turns in long sessions; `include_metrics = true` appends a deterministic read-only SQL telemetry rollup (totals, compactions, heaviest sessions, cross-session error recurrence, and max retry streaks); and `pair_subagents = true` balances top-level coordinator sessions with their heaviest worker sessions. Explicit `--query` citations take priority. The turn and character limits still apply. Check the coverage counts and inspect omitted material before acting on an incomplete record.

To see each verdict on invented evidence, with no model: `python3 examples/retro/replay.py`.

## Review before reuse

Replay a failure and a successful control. For retrieval, check whether the returned text actually answers the question and whether an unrelated query gets a false answer. For advice, compare the same inputs with and without the advice. Record missed cases, unsupported answers and abstentions separately. Keep private archives outside the source tree; a passing extraction never authorizes deleting its source.
