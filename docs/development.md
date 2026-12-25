# Working on Agent Lake

Run commands from the checkout root. The [launcher](../bin/lake) also works
through a symlink and resolves command arguments from the caller's directory.
Set `LAKE_PYTHON` to choose another Python 3.11+ interpreter for the launcher.

## Where to start

- **Import:** [sync_lake](../lake/archive/sync_lake.py) reads ACap records through
  [parsers](../lake/parsers/). `LakeWriter` in `common.py` writes the
  [schema](../lake/archive/schema.sql). Check [site settings](../lake/site_config.py)
  before changing how hosts or excluded paths are handled.
- **Search:** [build_fts](../lake/search/build_fts.py) refreshes the index after
  the lake commits. Both the [CLI](../lake/cli.py) and [retrieval evaluation](../eval/retrieval_eval.py)
  use [query](../lake/search/query.py) for matching and [rerank](../lake/search/rerank.py)
  for match windows. An index failure can leave a successful import waiting for a retry.
- **Drafts:** start with a [workload](../workloads/). The [runner](../lake/extraction/run_workload.py)
  selects evidence, renders the prompt and checks a saved or generated answer.
  [Review](../lake/extraction/review.py) calculates verdicts from parsed labels
  and displays the selected turns. The runner records line ranges before joining
  the evidence, so an embedded blank line cannot end a citation.
  [Text handling](../lake/extraction/text.py) keeps speaker labels consistent with
  [project dossiers](../lake/extraction/build_dossier.py).

## Check a clean checkout

```sh
python3 -B tools/check_publish_clean.py
python3 -B -m unittest discover
./demo
```

Tests use temporary databases and a loopback server. The demo uses saved answers.
Run `python3 -B -m eval.retrieval_eval --help` for the separate retrieval benchmark.

With `zstd` and `rclone` on `PATH`, `python3 -B -m unittest -v tests.test_backup_restore`
also exercises a local restore. It copies the demo lake and ACap archive to a temporary
folder, verifies the manifest, rebuilds search in a new home and checks that
sync finds the restored archive without duplicating the session. It then rebuilds
an empty lake from that archive alone and checks the same search result.
No configured remotes are used. The test skips if either tool is missing.

The source check expects UTF-8 files without caches, databases or generated
reports. It verifies the reviewed logo by SHA-256. Use `--root DIRECTORY --json`
to inventory an export and `--blocklist FILE` for private literals, one per line.
Review contents and Git history separately. The checkout scan skips root `.git`.
