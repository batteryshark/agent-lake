#!/usr/bin/env python3
"""Rename the hosts in an existing lake to the names the site config now gives them.

Prints the plan by default; nothing changes without --apply. If two sessions, artifacts or
links would end up under one identity, it refuses the whole change: nothing is ever merged or
deleted. All changes are made in one transaction. Back up the lake first.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from typing import Any

from lake.parsers.common import LakeWriter
from lake.paths import default_lake_db
from lake.policy import canonical_host
from lake.site_config import record_policy, require_policy
from lake.archive.sync_lake import mark_fts_stale

# Every column that stores a '<harness>:<host>:<native_id>' key.
KEY_COLUMNS = (
    ('sessions', 'session_key'), ('sessions', 'parent_session_key'),
    ('sessions', 'fork_from_session_key'), ('sessions', 'root_session_key'),
    ('turns', 'session_key'), ('turns', 'sender_session_key'),
    ('blocks', 'session_key'),
    ('tool_invocations', 'session_key'), ('tool_invocations', 'spawned_session_key'),
    ('session_links', 'parent_session_key'), ('session_links', 'child_session_key'),
    ('harness_artifacts', 'session_key'), ('parse_issues', 'session_key'),
    ('session_compaction', 'session_key'),
)


def canonical_key(key: str) -> str:
    harness, sep, rest = key.partition(':')
    host, sep2, native = rest.partition(':')
    return f'{harness}:{canonical_host(host)}:{native}' if sep and sep2 else key


def make_plan(conn: sqlite3.Connection) -> dict[str, Any]:
    sessions: dict[str, list[str]] = defaultdict(list)
    for (key,) in conn.execute('SELECT session_key FROM sessions ORDER BY session_key'):
        sessions[canonical_key(key)].append(key)
    artifacts: dict[tuple, list[int]] = defaultdict(list)
    for number, harness, host, *rest in conn.execute(
            'SELECT artifact_id, harness, host, artifact_kind, name, content_sha256 FROM harness_artifacts'):
        artifacts[(harness, canonical_host(host), *rest)].append(number)
    hosts = {h: canonical_host(h) for (h,) in conn.execute(
        'SELECT host FROM sessions UNION SELECT host FROM harness_artifacts')}
    return {
        'sessions': sum(map(len, sessions.values())),
        'rename': [(old, new) for new, olds in sessions.items() for old in olds if old != new],
        'hosts': {h: c for h, c in hosts.items() if h != c},
        'collisions': [f'sessions {" and ".join(olds)}' for olds in sessions.values() if len(olds) > 1]
        + [f'artifacts {" and ".join(f"#{n}" for n in ids)} ({key[0]} {key[2]} {key[3]!r})'
           for key, ids in artifacts.items() if len(ids) > 1],
    }


def apply_plan(conn: sqlite3.Connection, plan: dict[str, Any]) -> None:
    conn.create_function('canonical_key', 1, canonical_key, deterministic=True)
    conn.create_function('canonical_host', 1, canonical_host, deterministic=True)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    # Plain UPDATEs: any collision the plan did not foresee violates a key and rolls everything back.
    for table, column in KEY_COLUMNS:
        if table in tables:
            conn.execute(f'UPDATE {table} SET {column} = canonical_key({column}) '
                         f'WHERE {column} IS NOT NULL AND canonical_key({column}) != {column}')
    for table in ('sessions', 'harness_artifacts'):
        conn.execute(f'UPDATE {table} SET host = canonical_host(host) WHERE canonical_host(host) != host')
    require_policy(conn)  # renaming must not smuggle in other changed settings
    record_policy(conn)
    mark_fts_stale(conn, [new for _, new in plan['rename']])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lake-db', type=Path, default=default_lake_db(), help='Lake to change (default: %(default)s)')
    ap.add_argument('--apply', action='store_true', help='Make the changes instead of printing the plan')
    args = ap.parse_args(argv)
    lake_db = args.lake_db.expanduser().absolute()
    try:
        # These modes refuse a missing file instead of creating one.
        mode = 'rw' if args.apply else 'ro'
        with closing(sqlite3.connect(f'{lake_db.as_uri()}?mode={mode}', uri=True, timeout=60.0)) as conn:
            if args.apply:
                conn.execute('BEGIN IMMEDIATE')  # no sync can change the lake between plan and rename
            plan = make_plan(conn)
            for old, new in sorted(plan['hosts'].items()):
                print(f'host {old} -> {new}')
            print(f'{plan["sessions"]:,} sessions: {len(plan["rename"]):,} to rename')
            if plan['collisions']:
                shown = '\n  - '.join(plan['collisions'][:20])
                raise ValueError(f'{len(plan["collisions"]):,} collision(s); nothing was changed:\n  - {shown}')
            if not args.apply:
                print('Plan only; nothing was changed. Back up the lake, then repeat with --apply.')
                return 0
            if not plan['hosts']:
                print('Every host already has its configured name; nothing was changed.')
                return 0
            apply_plan(conn, plan)  # closing without a commit rolls back
            LakeWriter.resolve_session_trees(SimpleNamespace(conn=conn))  # commits
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'canonicalize_hosts: {exc}', file=sys.stderr)
        return 2
    print('Done. The next sync refreshes the search index.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
