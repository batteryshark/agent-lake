# agent-lake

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

Read [the conversation](demo-data/conversation.json) beside [the accepted handoff](demo-data/answer-grounded.md).
The answers and comparison scores are examples. To see a false claim pass with a real citation,
run the retrospective example:

```sh
python3 -B examples/retro/replay.py
./bin/lake workload list
```

## Search your own data

**Upgrading an existing lake?** Read [the migration guide](MIGRATION.md) before writing.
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
searching: `python3 -B build_fts.py --rebuild`. Close other connections first. Keep an
unrecognized or damaged index for inspection and build to a new path. A matching file
path cannot detect a different database restored in place.

The existing `session-lake` storage names are retained. Defaults are
`~/.local/share/session-lake/` for data and `~/.config/session-lake/config.toml` for
optional configuration, respecting `XDG_DATA_HOME` and `XDG_CONFIG_HOME`. Select a
different config with `SESSION_LAKE_CONFIG`. CLI paths take precedence over
`SESSION_LAKE_DB`, `SESSION_LAKE_FTS_DB` and `SESSION_LAKE_RAW_DB`, then config, then
defaults. An existing default directory remains in use if its XDG counterpart is absent.
See [config.example.toml](config.example.toml) and check settings with `python3 -B site_config.py`.
Use `sync --accept-site-policy` only after reviewing the migration guide and restoring
the original host mappings and exclusions. Keep private settings outside the checkout. Optional backup and historical
import tools require separate software and configuration. For `backup_gdrive.py`, use
a fresh remote folder for every backup: an interrupted upload to a reused destination
can leave a mixture of old and new files. Verify the manifest and restore before relying
on a backup.

## Check a draft

Choose a project name from your lake. Use the same project, query and database for
rendering and checking. The checker reconstructs the evidence from the current database;
keep a snapshot if you need to reproduce a decision later.

```sh
./bin/lake workload render project-handoff --project order-export
./bin/lake workload --workload project-handoff --project order-export --answer draft.md --out checked.md
```

The seven questions cover `value-triage`, `correction-follow-through`, `project-handoff`,
`retro`, `skill-proposal`, `knowledge-article` and `eval-harvest`. Each prompt specifies
how to abstain. The checker validates structure, length and bracketed references such
as `[session_key#6]`. A citation can resolve and still contradict the claim. Review the
source and any missing evidence before using the result. See the
[workload catalog](EXTRACTION_CATALOG.md) for the limits of each check.

Exit 0 includes a valid abstention. Exit 1 means the answer failed and `--out` gets a
`.rejected` suffix; any previous accepted file remains. Exit 2 means the run could not
proceed. Use `--json` for the verdict and reasons. Use a separate destination for
each run. To request a new draft instead, replace `--answer draft.md` with
`--model MODEL --endpoint URL`. **This sends the selected evidence to the endpoint.**
Search with `--rerank` also sends excerpts to a model. Use trusted endpoints only.

## Compare benchmark reports

```sh
./bin/lake bench --compare demo-data/bench-baseline.json demo-data/bench-variant.json
```

Compare the same cases and judge in both runs. Read the warnings: only shared case IDs
count. Check regressions and the simple controls before acting on `KEEP`,
`MIXED / INVESTIGATE` or `RETIRE / NO GAIN`. The shipped cases are synthetic.
Scores from other suites are not comparable.

For live evaluation, `./bin/lake bench --help` describes `--model`, `--judge-model`,
`--skill` and `--base-url`. Choose an independent judge and explicitly select a trusted
server; environment variables can point to a paid endpoint. On shared servers pass
`--no-unload` to avoid asking a local model router to unload models.

## Verify a source copy

```sh
python3 -B check_publish_clean.py
python3 -B -m unittest -v test_*.py eval/test_applied_bench.py
```

The benchmark tests use a temporary loopback server. The privacy check expects a clean
UTF-8 tree without caches, databases or generated reports. Use `--root DIRECTORY --json`
to inventory an export and `--blocklist FILE` for additional private literals, one per line.
Review contents and Git history separately; the checkout scan skips root `.git`.

[MIT license](LICENSE)
