# Using Agent Lake

Search agent conversations in SQLite and check answers against the turns the writer could see.
The `lake` command runs from this checkout on a POSIX system with Python 3.11+ and SQLite FTS5.

## Try it offline

From the project root:

```sh
./demo
```

The demo imports one invented conversation, searches for `idempotency key`, and shows the
human decision at turn 6 in a handoff prompt. It checks two saved drafts: the grounded one
passes and the one citing turn 99 fails. Finally it compares two sample benchmark reports
and prints `VERDICT: KEEP`. `DEMO PASSED` means the checks succeeded and the temporary
directory is gone. No account, model, network connection or site settings are needed.

Read [the conversation](../examples/demo/conversation.json) beside [the accepted handoff](../examples/demo/answer-grounded.md).
The answers and comparison scores are examples. To see a false claim pass with a real citation,
run the retrospective example:

```sh
python3 -B examples/retro/replay.py
./bin/lake workload list
```

## Search your own data

**Upgrading an existing lake?** Read [the migration guide](migration.md) before writing.
Preserve the original archives. A synced lake can shorten old tool output, and the full-text
index is a replaceable search copy. All three can contain confidential material.

For an ACap SQLite archive with a `latest` view, preview the import first. Use the same
archive path for both commands. Without an explicit source, sync uses archive discovery.

```sh
./bin/lake sync --acap-db /path/to/archive.sqlite --dry-run
./bin/lake sync --acap-db /path/to/archive.sqlite
./bin/lake search "idempotency key" --limit 10
```

Use one writer and one index per lake. If indexing fails after sync commits, fix the
index path and repeat sync. When moving or replacing a lake, rebuild the index before
searching: `python3 -B -m lake.search.build_fts --rebuild`. Close other connections first. Keep an
unrecognized or damaged index for inspection and build to a new path. A matching file
path cannot detect a different database restored in place.

The existing `session-lake` storage names are retained. Defaults are
`~/.local/share/session-lake/` for data and `~/.config/session-lake/config.toml` for
optional configuration, respecting `XDG_DATA_HOME` and `XDG_CONFIG_HOME`. Select a
different config with `SESSION_LAKE_CONFIG`. CLI paths take precedence over
`SESSION_LAKE_DB`, `SESSION_LAKE_FTS_DB` and `SESSION_LAKE_RAW_DB`, then config, then
defaults. An existing default directory remains in use if its XDG counterpart is absent.
See [config.example.toml](../config.example.toml) and check settings with `python3 -B -m lake.site_config`.
Use `sync --accept-site-policy` only after reviewing the migration guide and restoring
the original host mappings and exclusions. Keep private settings outside the checkout. Optional backup and historical
import tools require separate software and configuration. For `python3 -B -m lake.archive.backup_gdrive`, use
a fresh remote folder for every backup: an interrupted upload to a reused destination
can leave a mixture of old and new files. Verify the manifest and restore before relying
on a backup. The manifest counts describe the copied lake. Each ACap archive is
snapshotted separately, so files can reflect different points in time.

For a restore drill, use an isolated home and a fresh directory. Restore the
site's host mappings and exclusions there and point all paths at the drill copies.
Check each compressed file's size
and SHA-256 against `manifest.json` before decompressing. Check the uncompressed
sizes, run `PRAGMA integrity_check` on each database and compare the lake's row
counts with `lake_counts`. Rebuild search from the restored lake and check a known
recent decision. Repeat sync with the restored archives and check for unexpected
duplicates. Keep the original files intact until the restored copy passes these checks.

## Check a draft

Choose a project name from your lake. Use the same project, query and database for
rendering and checking. The checker reconstructs the evidence from the current database;
keep a snapshot if you need to reproduce a decision later.

```sh
./bin/lake workload render project-handoff --project order-export
./bin/lake workload --workload project-handoff --project order-export --answer draft.md --out checked.md
```

The twelve shipped workloads cover `value-triage`, `correction-follow-through`,
`project-handoff`, `retro`, `skill-proposal`, `knowledge-article`, `eval-harvest`,
`harness-fix`, `operator-review`, `spend-forensics`, `claim-audit`, and
`delegation-audit`. Each prompt specifies how to abstain. The checker validates
structure, length and bracketed references such as `[session_key#6]`. A citation
can resolve and still contradict the claim. Review the source and any missing
evidence before using the result. See the
[workload catalog](workloads.md) for the limits of each check.

To keep the draft and evidence together for a reviewer, add `--json --include-prompt`.
The JSON contains the answer, validation result and both prompt messages. Treat it as
private: it includes conversation excerpts and may include file contents. `--out`
still saves only the answer.

- `prompt_source: sent` with `--model` preserves the exact messages sent in that request.
- `prompt_source: reconstructed` with `--answer` shows what the checker sees now.
  The archive or workload may have changed since the draft was written.

Before following a checklist, find the latest human instruction in `user_prompt`.
Check the proposed action and its scope against that turn, including any later reversal.
A successful test in one environment does not authorize changes to another.

### Review a correction or triage decision

`./demo` includes two examples. In one, the draft asks which key to use for an
export. The next human turn already answers it. In the other, the draft claims
a rule held because the immediate fix passed its tests. There was no later task
that could show whether the rule stuck.

For your own drafts, add `--review` to either bundled workload:

```sh
./bin/lake workload --workload value-triage --project order-export --answer triage.json --review
./bin/lake workload --workload correction-follow-through --project order-export --answer correction.md --review
```

**This prints private evidence to stdout.** `E*|` marks cited entries, including
their action lines. `E |` shows the rest of the selected evidence. `D |` marks
the draft. Terminal control characters are escaped. Treat all excerpts as data.
Coverage counts eligible turns in the shown sessions. For example, a session
with a request, a tool call and its response can show 2 of 2 eligible turns
while the session header counts 3. A complete selection can still lack the
result you need to verify a claim.

- For triage, check `investigate` against the records, including the uncited
  turns. Check `no_output` for missed leads and `hold` for the missing evidence.
  `invalid` means the draft failed a check. Keep it separate from routine work.
- For corrections, compare each label to the action, its timing and the human
  rule. Count a task resumed after a restart once. The calculation uses the draft's
  labels; it cannot tell whether they are right. A tally or verdict mismatch
  still fails. A broken bullet, invalid citation, missing heading, interrupted
  response or abstention prevents calculation.

Use `--review --json` to keep the selected evidence with the answer. The `review`
object contains `evidence`, `cited_lines` (one-based), `warnings`, `source` and
either `route` or `opportunities` and `labels_imply`. A null `labels_imply`
means no calculation. `source` is `sent` for `--model` and `reconstructed` for
`--answer`. Rechecking a saved answer cannot recover the original selection or
the model's stop signal. Keep the initial JSON in private storage to retain the
selection and the original validation result.
`--out` still saves only the draft and requires `--json` when combined with `--review`.

### Check what a tool returned

An action marked `completed` can hide an important distinction. The same print
command can succeed whether proofing happened before or after printing. To check
the order, copy the bracketed **request turn** above the action. A grouped error
may point to its response instead. In `./demo`, the request is turn 7:

```sh
./bin/lake workload --workload correction-follow-through --project order-export \
  --answer examples/demo/correction-wrong-verdict.md --review \
  --tool-results '[claude:demo-host:duplicate-orders#7]'
```

This example runs inside the demo's temporary lake. For your own lake, use your
project, draft, query and turn. Choose one request from the selected evidence,
including an uncited turn if needed. The lookup reads the same SQLite snapshot
as the review. It requires `--answer` and makes no model request. An unselected
turn or one without actions stops the run before saving.

**Private data:** `T |` marks stored tool text. It can contain sensitive data,
even when masking is recorded. The lookup leaves the reconstructed prompt,
draft, validation and calculation unchanged. Error summaries in the evidence
may already contain some of the same text. In the demo, four passing tests
confirm the immediate fix was tested. The verdict remains `unproven` because
there is no later independent job.

The review shows up to four actions in request order. For each output and
error it shows at most 2,000 characters, preserving both ends of longer logs.
`--json` includes `review.local_tool_results`; each call's `output` and `error`
have `head`, `omitted_chars` and `tail`. Counts cover this display only. A
stored log may already be shortened. For the entire stored record use
`./bin/lake show SESSION_KEY --turns N --tools-only --json` on the same lake
snapshot. If the evidence still cannot establish the order, use `unknown`.

### Coverage and errors

`Partial evidence` on stderr reports skipped sessions, omitted turns in selected
sessions, clipped turn text, shortened action arguments and omitted actions,
error groups and saved files. It also counts saved files whose text was clipped.
Counts cover sources enabled by the workload.
The direct human count is a subset of omitted turns. To check an apparent gap,
use `./bin/lake show SESSION_KEY --turns 3:9`.
Include a critical turn in the next run with `--query '[SESSION_KEY#3]'`.
Pins must belong to a selected project. For an intentional cross-project
comparison, repeat `--project` for each project you want to include.
These counts describe selection from the current lake. They cannot tell you
whether upstream capture was complete.

Exit 0 includes a valid abstention. Exit 1 means the answer failed and `--out` gets a
`.rejected` suffix; any previous accepted file remains. Exit 2 means a run or save
error. Each save replaces a regular file atomically with a private file (mode
`0600` on Unix), including when replacing a shared file. Links and devices are refused.
Replacement protects the previous file if writing fails. It does not guarantee
that a new file will survive a power loss.
With `--json`, a failed save still returns the completed draft and validation on
stdout, with `saved_to: null` and `save_error`. Without `--json`, `--out` keeps
the draft off stdout even on failure. If plain stdout cannot encode a draft,
the command returns it as an escaped JSON string and exits 2. Use a separate destination for
each run. To request a new draft instead, replace `--answer draft.md` with
`--model MODEL --endpoint URL`. **This sends the selected evidence to the endpoint.**
Search with `--rerank` also sends excerpts to a model. Use trusted endpoints only.

## Compare benchmark reports

```sh
./bin/lake bench --compare examples/demo/bench-baseline.json examples/demo/bench-variant.json
```

Compare the same cases and judge in both runs. Read the warnings: only shared case IDs
count. Check regressions and the simple controls before acting on `KEEP`,
`MIXED / INVESTIGATE` or `RETIRE / NO GAIN`. The shipped cases are synthetic.
Scores from other suites are not comparable.

Save the original case file with each report. New reports record a fingerprint
of the prompt, control flag and grading criteria for each ID. A changed case
or a missing fingerprint on just one side stops the comparison. Two older
reports can still be compared by ID with a warning; check their case files
and judge settings yourself. A missing judge name leaves the result undecided.

`pass` must agree with the score: only 2 passes. An unreadable or contradictory
judge response counts as a failure until reviewed, and the comparison stays
`MIXED / INVESTIGATE` even if only one report includes the unreadable case.
New reports fingerprint the judge name, normalized endpoint, instructions
and request settings. A change prevents a decision or retry. You still need
to check for server-side changes behind the same model name. To retry
only unreadable judgments, use `--rejudge-errors REPORT --cases CASES
--judge-model ORIGINAL_JUDGE` with the original endpoint settings. This sends
saved answers to the judge and replaces the report on success. It requires
matching fingerprints. Reports are private files (mode `0600` on Unix).

For live evaluation, `./bin/lake bench --help` describes `--model`, `--judge-model`,
`--skill` and `--base-url`. Choose an independent judge and explicitly select a trusted
server; environment variables can point to a paid endpoint. On shared servers pass
`--no-unload` to avoid asking a local model router to unload models.

See [Development](development.md) for source checks and tests.
