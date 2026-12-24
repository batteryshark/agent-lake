# Moving an existing lake to site settings

Earlier versions had one site's host names, excluded folders, project folders, backup destination and import list written into the code. Those now come from an optional config file. A new user needs none of this. If you already have a lake, set the config up **before** the first sync with the new code, because three things depend on it:

- **Identity.** Sessions are filed as `harness:host:id`. If a host gets a different name, its archive is ingested a second time under that name.
- **Privacy.** Folders the old code excluded are ingested unless you list them.
- **Pins.** Compaction is irreversible, and pins match project names. Project names come from the folder anchors.

Default locations have not moved. `~/.config/session-lake/config.toml` and `~/.local/share/session-lake/` are still used, also when `XDG_CONFIG_HOME` or `XDG_DATA_HOME` is set and nothing exists there yet.

## Steps

1. Stop the scheduled sync and backup, and back up the lake.
2. Write the config, starting from [config.example.toml](../config.example.toml). Keep your existing path keys. Copy the values from your old code:

   | Old code | Config |
   | --- | --- |
   | `HOST_ALIASES` in `policy.py` | `[hosts.aliases]`, and `hosts.local` for this machine |
   | `RECEIVED_PEER_HOSTS` in `sync_lake.py` | `[hosts.peers]` |
   | `EXCLUDED_FOLDERS` in `policy.py` | `exclude.folders` |
   | folder list in `project_name_from_cwd` | `projects.anchors`, complete and in the same order |
   | `REMOTE_ROOT` in `backup_gdrive.py` | `backup.remote` |
   | `STATUS.md` beside the code | `backup.status_file` |
   | snapshot lists in `ingest_all.py` | `[[ingest.sources]]`, with `key` set to the old stage key so finished imports are not repeated |
   | default models in `extract_project.py` | `[extract]` |

   Include `[hosts]` and `[exclude]` even if they are empty. For a lake that predates these settings, they are how you say the defaults are right.
3. Check, without writing anything:

   ```sh
   python3 -B -m lake.site_config --lake-db /path/to/lake.sqlite
   ./bin/lake sync --dry-run
   python3 -B -m lake.archive.backup_gdrive --dry-run
   ```

   The dry run should report about as many new sessions as a normal sync. Thousands of new sessions mean a host name is wrong.
4. Run one sync by hand. The sync records the settings in the lake.
   If a schedule calls a Python file at the checkout root, update it before restarting.
   Use the absolute path to `bin/lake sync` for sync. For backup, set the working
   directory to the checkout and run `python3 -B -m lake.archive.backup_gdrive`.

To go back, restore the old code and the lake backup together. The old code ignores the new config sections and the recorded settings, but any session ingested in between stays.

## When a tool refuses

Later syncs compare the current settings with the recorded ones. A missing or changed config stops the sync before it writes. Adding aliases for hosts the lake has not seen, or adding exclusions, needs no confirmation.

| Message | What to do |
| --- | --- |
| *built before site settings were recorded* | Add `[hosts]` and `[exclude]` as above. |
| *lake holds host … now called …* | You added an alias for a host already in the lake. Run `python3 -B -m lake.archive.canonicalize_hosts`, read the plan, back up, then add `--apply`. |
| *this machine was … and is now …* | Set `hosts.local` to the old name. If it really is another machine, list both in `hosts.distinct`. |
| *already filed under host …* | One session arrived from two hosts. Add an alias if they are one machine. List both in `hosts.distinct` if they are two. |
| *no longer excluded*, *anchors changed* | Restore the setting. If you meant it, run the sync once with `--accept-site-policy`. |

`canonicalize_hosts.py` never merges or deletes. If two sessions, artifacts or links would end up with the same identity, it lists them and changes nothing. Keep the two host names in that case: remove the alias, and list both under `hosts.distinct`. Excluding a folder stops new ingestion only; sessions already in the lake stay there.
