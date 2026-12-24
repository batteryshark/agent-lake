#!/usr/bin/env python3
"""Keep a compacted session-lake database current: ingest, compact, re-index.

Each run performs three idempotent steps:
  1. Ingest new and updated sessions/artifacts from ACap archives (opened `mode=ro`).
  2. Apply the Tier-1 policy of compact_lake.py in place to sessions that have cooled
     past `--hot-days`, advancing their `session_compaction` watermark.
  3. Incrementally refresh the companion FTS5 index.

Compaction is lossy for the lake it runs on, so the configured raw lake is refused.
Freed pages are reused by later syncs; the file itself only shrinks after a VACUUM.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

from lake.search import build_fts
from lake.archive.compact_lake import COMPACTION_SCHEMA_SQL
from lake.parsers.acap_ingester import parse_acap_artifacts, parse_acap_sqlite
from lake.parsers.common import LakeWriter, SessionBundle, refuse_identity_conflict
from lake.paths import SCHEMA_SQL_PATH, default_fts_db, default_lake_db, default_raw_lake_db
from lake.policy import canonical_host
from lake.site_config import acap_archives, local_host, received_root, record_policy, require_policy, site

ACAP_RECEIVED_DIR = 'acap-received'

DIGEST_KEY = 'acap_sha256'              # in sessions.meta_json: content last ingested
FTS_STALE_KEY = 'fts_stale_sessions'    # in compaction_meta: rewritten since last FTS refresh
PINNED_KEY = 'pinned_projects'          # in compaction_meta: shared with compact_lake.py

DEFAULT_HOT_DAYS = 7
DEFAULT_MAX_TOOL_CHARS = 500
HEAD_CHARS = 300
TAIL_CHARS = 150
MARKER_CHARS = 40                       # upper bound for the text around head and tail
COMPACTION_BATCH = 200


# --- ACap sources -----------------------------------------------------------

@dataclass(frozen=True)
class AcapSource:
    path: Path
    host: str


def host_for_archive(path: Path) -> str:
    """Received archives belong to the peer they came from; all others to this machine."""
    parts, root = path.parts, received_root()
    if path.is_relative_to(root) and len(path.relative_to(root).parts) > 1:
        peer = path.relative_to(root).parts[0]
    elif ACAP_RECEIVED_DIR in parts[:-2]:
        peer = parts[parts.index(ACAP_RECEIVED_DIR) + 1]
    else:
        return local_host()
    return canonical_host(site().peers.get(peer, peer))


def discover_acap_sources(explicit: Iterable[Path] | None = None, *, home: Path | None = None) -> list[AcapSource]:
    if not explicit:
        return [AcapSource(a.path, a.host) for a in acap_archives(home)]
    paths = [p.expanduser().absolute() for p in explicit]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'ACap archive not found: {", ".join(missing)}')
    return [AcapSource(p, host_for_archive(p)) for p in dict.fromkeys(paths)]


# --- Ingest -----------------------------------------------------------------

def bundle_digest(bundle: SessionBundle) -> str:
    content = {k: v for k, v in vars(bundle).items() if k not in ('source_ref', 'meta')}
    return hashlib.sha256(json.dumps(content, default=vars, sort_keys=True).encode()).hexdigest()


def classify_session(lake: sqlite3.Connection, bundle: SessionBundle, digest: str) -> str:
    """Return 'new', 'updated' or 'unchanged'. A sync never reduces a session's turn count."""
    row = lake.execute(
        'SELECT turn_count, thinking_block_count, source_ref, meta_json FROM sessions WHERE session_key = ?',
        (bundle.session_key,),
    ).fetchone()
    if row is None:
        return 'new'
    old_turns, old_thinking, source_ref, meta_json = row
    turns = len(bundle.turns)
    thinking = sum(b.kind in ('thinking', 'thinking_summary', 'thinking_redacted') for t in bundle.turns for b in t.blocks)
    if (turns, thinking) > (old_turns or 0, old_thinking or 0):
        return 'updated'
    # Same size but edited in place: only trust the archive this session came from.
    if turns == old_turns and source_ref == bundle.source_ref:
        if json.loads(meta_json or '{}').get(DIGEST_KEY) != digest:
            return 'updated'
    return 'unchanged'


def replace_session(writer: LakeWriter, bundle: SessionBundle) -> bool:
    """Write a bundle over any existing copy, resetting its compaction state."""
    key = (bundle.session_key,)
    # Indexed deletes, children first, as in LakeWriter.write_session.
    for table in ('tool_invocations', 'blocks', 'turns', 'sessions', 'session_compaction'):
        writer.conn.execute(f'DELETE FROM {table} WHERE session_key = ?', key)
    return writer.write_session(bundle, check_identity=False)


def read_source(records: Iterator[Any], source: AcapSource, errors: list[str]) -> Iterator[Any]:
    """Yield parsed records; an unreadable archive must not block the other sources."""
    try:
        yield from records
    except (sqlite3.Error, ValueError, TypeError, AttributeError) as exc:
        errors.append(f'{source.path}: {type(exc).__name__}: {exc}')


def ingest_sources(
    lake: sqlite3.Connection, writer: LakeWriter, sources: list[AcapSource], errors: list[str],
) -> tuple[dict[str, str], int]:
    """Ingest into `writer`, comparing against `lake`. Return ({session_key: status}, new artifacts).

    `lake` is `writer.conn` for a real sync and a read-only connection for a dry run.
    """
    changed: dict[str, str] = {}
    artifacts = 0
    writer.conn.execute('BEGIN IMMEDIATE')
    for source in sources:
        for bundle in read_source(parse_acap_sqlite(source.path, host=source.host), source, errors):
            digest = bundle_digest(bundle)
            # Overlapping archives: compare with the copy this run already wrote.
            current = writer.conn if bundle.session_key in changed else lake
            status = classify_session(current, bundle, digest)
            if status == 'unchanged':
                continue
            if status == 'new':
                # Raises: filing one conversation under two hosts would duplicate the whole archive.
                for conn in {id(c): c for c in (lake, writer.conn)}.values():
                    refuse_identity_conflict(conn, bundle)
            bundle.meta[DIGEST_KEY] = digest
            writer.conn.execute('SAVEPOINT one_session')
            try:
                if replace_session(writer, bundle):
                    changed.setdefault(bundle.session_key, status)
            except (ValueError, sqlite3.IntegrityError, sqlite3.InterfaceError, sqlite3.ProgrammingError) as exc:
                writer.conn.execute('ROLLBACK TO one_session')
                errors.append(f'{bundle.source_ref}: {type(exc).__name__}: {exc}')
            writer.conn.execute('RELEASE one_session')

        for artifact in read_source(parse_acap_artifacts(source.path, host=source.host), source, errors):
            try:
                artifacts += writer.write_artifact(artifact)
            except (ValueError, sqlite3.InterfaceError, sqlite3.ProgrammingError) as exc:
                errors.append(f'{artifact.source_ref}: {type(exc).__name__}: {exc}')
    if changed:
        mark_fts_stale(writer.conn, changed)
        writer.resolve_session_trees()
    writer.conn.commit()
    return changed, artifacts


# --- Rolling Tier-1 compaction ----------------------------------------------

@dataclass(frozen=True)
class CompactionPolicy:
    hot_days: int
    cutoff_iso: str
    pinned: tuple[str, ...]
    max_tool_chars: int

    @property
    def stub_params(self) -> dict[str, int]:
        # The compact_lake.py preview sizes, scaled down only when the limit is too small for them.
        head = max(1, min(HEAD_CHARS, self.max_tool_chars * 3 // 5))
        tail = max(1, min(TAIL_CHARS, self.max_tool_chars * 3 // 10))
        return {
            'head': head,
            'tail': tail,
            # A stub must always be shorter than what it replaces.
            'limit': max(self.max_tool_chars, head + tail + MARKER_CHARS),
            'stub_max': HEAD_CHARS + TAIL_CHARS + MARKER_CHARS,
        }


def _stub(col: str, sep: str) -> str:
    return (
        f"SUBSTR({col}, 1, :head) || {sep} || '... [compacted: ' || LENGTH({col}) || ' chars] ...' "
        f"|| {sep} || SUBSTR({col}, -:tail)"
    )


def _oversized(col: str) -> str:
    # Existing stubs are left alone so the recorded original length survives a smaller limit.
    return (
        f"LENGTH({col}) > :limit "
        f"AND NOT (LENGTH({col}) <= :stub_max AND INSTR({col}, '... [compacted: ') > 0)"
    )


_NON_ERROR_TOOL = 'session_key = :key AND COALESCE(is_error, 0) = 0'
_NON_ERROR_RESULT = """session_key = :key AND kind = 'tool_result'
    AND NOT EXISTS (SELECT 1 FROM tool_invocations e WHERE e.session_key = blocks.session_key
                    AND e.call_id = blocks.call_id AND COALESCE(e.is_error, 0) != 0)
    AND NOT EXISTS (SELECT 1 FROM tool_invocations e WHERE e.response_turn_id = blocks.turn_id
                    AND COALESCE(e.is_error, 0) != 0)"""

# (report name, table, column, separator, eligible rows, extra assignments)
COMPACTED_FIELDS = (
    ('tool_arguments', 'tool_invocations', 'arguments_json', "' '", _NON_ERROR_TOOL, ''),
    ('tool_outputs', 'tool_invocations', 'output_text', 'CHAR(10)', _NON_ERROR_TOOL, ''),
    # raw_json duplicates the full result text, so it goes with it.
    ('tool_result_blocks', 'blocks', 'text', 'CHAR(10)', _NON_ERROR_RESULT, ', raw_json = NULL'),
)


def compact_session(conn: sqlite3.Connection, key: str, policy: CompactionPolicy, *, apply: bool) -> Counter[str]:
    params = {'key': key, **policy.stub_params}
    stats: Counter[str] = Counter()
    for name, table, col, sep, eligible, extra in COMPACTED_FIELDS:
        where = f'{eligible} AND {_oversized(col)}'
        rows, saved = conn.execute(
            f'SELECT COUNT(*), COALESCE(SUM(LENGTH({col}) - LENGTH({_stub(col, sep)})), 0) FROM {table} WHERE {where}',
            params,
        ).fetchone()
        stats[name] += rows
        stats['chars_removed'] += saved
        if apply and rows:
            conn.execute(f'UPDATE {table} SET {col} = {_stub(col, sep)}{extra} WHERE {where}', params)
    return stats


def roll_compaction(
    conn: sqlite3.Connection, policy: CompactionPolicy, *, now_iso: str, apply: bool, skip: Iterable[str] = (),
) -> Counter[str]:
    """Compact every cooled, unpinned session holding turns beyond its watermark."""
    skipped = frozenset(skip)
    stats: Counter[str] = Counter({name: 0 for name in ('sessions', 'chars_removed', *(f[0] for f in COMPACTED_FIELDS))})
    rows = conn.execute("""
        SELECT s.session_key, LOWER(COALESCE(s.project_name, '')), COALESCE(s.ended_at, s.started_at, ''),
               c.tier, c.compacted_through_seq,
               COALESCE((SELECT MAX(t.seq) FROM turns t WHERE t.session_key = s.session_key), 0)
        FROM sessions s LEFT JOIN session_compaction c ON c.session_key = s.session_key
    """).fetchall()

    def save_watermark(key: str, tier: str, seq: int | None) -> None:
        conn.execute('INSERT OR REPLACE INTO session_compaction VALUES (?, ?, ?, ?)', (key, tier, seq, now_iso))

    batch: list[str] = []
    for key, project, last_active, tier, watermark, max_seq in rows:
        if key in skipped:
            continue
        raw_tier = 'pinned_raw' if project in policy.pinned else 'hot_raw' if last_active >= policy.cutoff_iso else None
        if raw_tier:
            # Pinning cannot restore compacted text, so an existing watermark stays truthful.
            if apply and watermark is None and tier != raw_tier:
                save_watermark(key, raw_tier, None)
            continue
        if watermark is not None and watermark >= max_seq:
            continue
        stats.update(compact_session(conn, key, policy, apply=apply))
        stats['sessions'] += 1
        if apply:
            save_watermark(key, 'tier1_compacted', max_seq)
            batch.append(key)
            if len(batch) >= COMPACTION_BATCH:
                mark_fts_stale(conn, batch)
                conn.commit()
                batch.clear()
    if apply:
        mark_fts_stale(conn, batch)
        save_policy(conn, policy, now_iso, compacted=bool(stats['sessions']))
        conn.commit()
    return stats


# --- compaction_meta ----------------------------------------------------------

def get_meta(conn: sqlite3.Connection, key: str, default: str) -> str:
    row = conn.execute('SELECT value FROM compaction_meta WHERE key = ?', (key,)).fetchone()
    return row[0] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    if get_meta(conn, key, '') != value:
        conn.execute('INSERT OR REPLACE INTO compaction_meta VALUES (?, ?)', (key, value))


def save_policy(conn: sqlite3.Connection, policy: CompactionPolicy, now_iso: str, *, compacted: bool) -> None:
    tiers = dict(conn.execute('SELECT tier, COUNT(*) FROM session_compaction GROUP BY tier ORDER BY tier'))
    set_meta(conn, 'schema_version', 'tier1-v1')
    set_meta(conn, 'hot_days', str(policy.hot_days))
    set_meta(conn, 'max_tool_chars', str(policy.max_tool_chars))
    set_meta(conn, PINNED_KEY, json.dumps(policy.pinned))
    set_meta(conn, 'tier_counts', json.dumps(tiers))
    if compacted:
        set_meta(conn, 'compacted_at', now_iso)
        set_meta(conn, 'cutoff_iso', policy.cutoff_iso)


def mark_fts_stale(conn: sqlite3.Connection, keys: Iterable[str]) -> None:
    """Remember rewritten sessions until an FTS refresh succeeds, even across --skip-fts runs."""
    stale = set(json.loads(get_meta(conn, FTS_STALE_KEY, '[]')))
    set_meta(conn, FTS_STALE_KEY, json.dumps(sorted(stale.union(keys))))


# --- FTS --------------------------------------------------------------------

def refresh_fts(lake_db: Path, fts_db: Path) -> dict[str, Any]:
    with closing(build_fts.open_lake_readonly(lake_db)) as lake:
        stale = json.loads(get_meta(lake, FTS_STALE_KEY, '[]'))
        if build_fts.should_full_build(fts_db, False, lake_db):
            result = build_fts.run_full_build(lake, fts_db, lake_db, batch_size=50000, optimize=True, quiet=True)
        else:
            # build_fts detects changes by row counts, which in-place compaction does not alter.
            with closing(sqlite3.connect(fts_db, timeout=60.0)) as fts, fts:
                fts.executemany('UPDATE fts_session_state SET turn_count = -1 WHERE session_key = ?', [(k,) for k in stale])
            result = build_fts.run_incremental_update(lake, fts_db, lake_db, optimize=False, quiet=True)
    if stale:
        with closing(sqlite3.connect(lake_db, timeout=60.0)) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            remaining = set(json.loads(get_meta(conn, FTS_STALE_KEY, '[]'))).difference(stale)
            set_meta(conn, FTS_STALE_KEY, json.dumps(sorted(remaining)))
    return result


# --- Orchestration ------------------------------------------------------------

def open_lake_for_dry_run(lake_db: Path) -> sqlite3.Connection:
    """Open the lake read-only, supplying anything it lacks from temporary or in-memory tables."""
    if not lake_db.exists():
        conn = sqlite3.connect(':memory:')
        conn.executescript(SCHEMA_SQL_PATH.read_text(encoding='utf-8') + COMPACTION_SCHEMA_SQL)
        return conn
    conn = sqlite3.connect(lake_db.as_uri() + '?mode=ro', uri=True, timeout=60.0)
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if 'session_compaction' not in present:
        conn.execute('CREATE TEMP TABLE session_compaction (session_key TEXT PRIMARY KEY, tier TEXT, compacted_through_seq INTEGER, compacted_at TEXT)')
    if 'compaction_meta' not in present:
        conn.execute('CREATE TEMP TABLE compaction_meta (key TEXT PRIMARY KEY, value TEXT)')
    return conn


@contextmanager
def open_writer(lake_db: Path) -> Iterator[LakeWriter]:
    writer = LakeWriter(lake_db)
    try:
        writer.conn.execute('PRAGMA busy_timeout = 60000')
        writer.conn.executescript(COMPACTION_SCHEMA_SQL)
        yield writer
    except BaseException:
        writer.conn.rollback()  # LakeWriter.close() commits whatever is pending
        raise
    finally:
        writer.close()


def make_policy(
    lake: sqlite3.Connection, *, hot_days: int, pin_projects: Iterable[str] | None, max_tool_chars: int, now: datetime,
) -> CompactionPolicy:
    # Compaction is irreversible: pins stay in force until they are explicitly replaced.
    pins = json.loads(get_meta(lake, PINNED_KEY, '[]')) if pin_projects is None else pin_projects
    return CompactionPolicy(
        hot_days=hot_days,
        cutoff_iso=(now - timedelta(days=hot_days)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        pinned=tuple(sorted({p.strip().lower() for p in pins if p.strip()})),
        max_tool_chars=max_tool_chars,
    )


def count_new_artifacts(lake: sqlite3.Connection, scratch: sqlite3.Connection) -> int:
    return sum(
        lake.execute(
            'SELECT 1 FROM harness_artifacts WHERE (harness, host, artifact_kind, name, content_sha256) = (?, ?, ?, ?, ?)', row,
        ).fetchone() is None
        for row in scratch.execute('SELECT harness, host, artifact_kind, name, content_sha256 FROM harness_artifacts')
    )


def sync_lake(
    lake_db: Path,
    fts_db: Path,
    sources: list[AcapSource],
    *,
    hot_days: int = DEFAULT_HOT_DAYS,
    pin_projects: Iterable[str] | None = None,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    skip_fts: bool = False,
    dry_run: bool = False,
    accept_site_policy: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one sync and return its report. `pin_projects=None` keeps the pins stored in the lake."""
    if hot_days < 0 or max_tool_chars < 1:
        raise ValueError('hot_days must be >= 0 and max_tool_chars >= 1')
    lake_db, fts_db = lake_db.expanduser().resolve(), fts_db.expanduser().resolve()
    if lake_db == default_raw_lake_db().resolve():
        raise ValueError(f'Refusing to compact the raw lake in place: {lake_db}')
    if lake_db == fts_db:
        raise ValueError('--lake-db and --fts-db must be different files')

    started = time.monotonic()
    now = now or datetime.now(timezone.utc)
    now_iso = now.strftime('%Y-%m-%dT%H:%M:%SZ')
    options = {'hot_days': hot_days, 'pin_projects': pin_projects, 'max_tool_chars': max_tool_chars, 'now': now}
    errors: list[str] = []

    if dry_run:
        # Write would-be changes to a throwaway lake so both modes share one code path.
        with tempfile.TemporaryDirectory(prefix='sync-lake-') as tmp, closing(open_lake_for_dry_run(lake_db)) as lake:
            require_policy(lake, accept=accept_site_policy)
            with open_writer(Path(tmp) / 'scratch.sqlite') as scratch:
                policy = make_policy(lake, **options)
                changed, _ = ingest_sources(lake, scratch, sources, errors)
                artifacts = count_new_artifacts(lake, scratch.conn)
                compaction = roll_compaction(lake, policy, now_iso=now_iso, apply=False, skip=changed)
                compaction.update(roll_compaction(scratch.conn, policy, now_iso=now_iso, apply=False))
    else:
        if lake_db.exists():
            # Checked read-only first, so a refused lake is left byte-for-byte as it was.
            with closing(open_lake_for_dry_run(lake_db)) as lake:
                if lake.execute("SELECT 1 FROM sqlite_master WHERE name = 'sessions'").fetchone():
                    require_policy(lake, accept=accept_site_policy)
        with open_writer(lake_db) as writer:
            record_policy(writer.conn)
            writer.conn.commit()
            policy = make_policy(writer.conn, **options)
            changed, artifacts = ingest_sources(writer.conn, writer, sources, errors)
            compaction = roll_compaction(writer.conn, policy, now_iso=now_iso, apply=True)

    statuses = Counter(changed.values())
    return {
        'lake_db': str(lake_db),
        'fts_db': str(fts_db),
        'dry_run': dry_run,
        'sources': [{'path': str(s.path), 'host': s.host} for s in sources],
        'ingest': {
            'sessions_new': statuses['new'],
            'sessions_updated': statuses['updated'],
            'artifacts_new': artifacts,
        },
        'compaction': {
            'hot_days': policy.hot_days,
            'cutoff': policy.cutoff_iso,
            'pinned_projects': list(policy.pinned),
            'max_tool_chars': policy.max_tool_chars,
            **compaction,
        },
        'fts': None if skip_fts or dry_run else refresh_fts(lake_db, fts_db),
        'errors': errors,
        'elapsed_s': round(time.monotonic() - started, 2),
    }


# --- CLI ----------------------------------------------------------------------

def format_summary(report: dict[str, Any]) -> str:
    ingest, comp, fts = report['ingest'], report['compaction'], report['fts']
    if fts is None:
        fts_line = 'skipped'
    elif fts['mode'] == 'full':
        fts_line = f'full build, {fts["sessions"]:,} sessions'
    else:
        fts_line = f'{fts["sessions_updated"]:,} sessions and {fts["artifacts_updated"]:,} artifacts refreshed'
    lines = [
        f'session-lake sync{" (dry run, nothing written)" if report["dry_run"] else ""}: {report["lake_db"]}',
        f'  Sources     {len(report["sources"])} ACap archive(s)'
        + ('' if report['sources'] else '; nothing to ingest (pass --acap-db or set [acap] in the config)'),
        *(f'              {s["host"]}: {s["path"]}' for s in report['sources']),
        f'  Ingest      {ingest["sessions_new"]:,} new, {ingest["sessions_updated"]:,} updated sessions; '
        f'{ingest["artifacts_new"]:,} new artifacts',
        f'  Compaction  {comp["sessions"]:,} sessions last active before {comp["cutoff"]}; '
        f'{comp["chars_removed"]:,} chars removed',
        f'              {comp["tool_outputs"]:,} outputs, {comp["tool_arguments"]:,} arguments, '
        f'{comp["tool_result_blocks"]:,} result blocks',
        f'  Pinned      {", ".join(comp["pinned_projects"]) or "none"}',
        f'  FTS         {fts_line}',
        f'  Elapsed     {report["elapsed_s"]:.2f}s',
    ]
    if report['errors']:
        lines.append(f'  Errors      {len(report["errors"])}')
        lines += [f'              {e[:200]}' for e in report['errors'][:5]]
    return '\n'.join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog='lake sync', description='Sync ACap archives into the local lake.')
    ap.add_argument('--lake-db', type=Path, default=default_lake_db(), help='Lake to update (default: %(default)s)')
    ap.add_argument('--fts-db', type=Path, default=default_fts_db(), help='Companion FTS5 index (default: %(default)s)')
    ap.add_argument('--acap-db', type=Path, action='append', metavar='PATH',
                    help='ACap archive to read; repeatable (default: the local and all received archives)')
    ap.add_argument('--hot-days', type=int, default=DEFAULT_HOT_DAYS,
                    help='Keep sessions active within the last N days raw (default: %(default)s)')
    ap.add_argument('--pin-projects', nargs='*', default=None, metavar='PROJECT',
                    help='Projects to keep raw, replacing the stored pins; no names clears them (default: stored pins)')
    ap.add_argument('--max-tool-chars', type=int, default=DEFAULT_MAX_TOOL_CHARS,
                    help='Compact cooled non-error tool text longer than N chars (default: %(default)s)')
    ap.add_argument('--skip-fts', action='store_true', help='Do not refresh the FTS index')
    ap.add_argument('--dry-run', action='store_true', help='Report what would change without writing')
    ap.add_argument('--accept-site-policy', action='store_true',
                    help='Accept changed site settings for an existing lake (see docs/migration.md)')
    ap.add_argument('--json', action='store_true', help='Print the full report as JSON')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = sync_lake(
            args.lake_db,
            args.fts_db,
            discover_acap_sources(args.acap_db),
            hot_days=args.hot_days,
            pin_projects=args.pin_projects,
            max_tool_chars=args.max_tool_chars,
            skip_fts=args.skip_fts,
            dry_run=args.dry_run,
            accept_site_policy=args.accept_site_policy,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'sync_lake: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else format_summary(report))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
