#!/usr/bin/env python3
"""Build and incrementally update the companion FTS5 search index for session-lake.

Reads strictly read-only from session-lake.sqlite and writes to a separate companion
SQLite FTS5 database (default: session-lake-fts.sqlite).

Indexed FTS5 virtual tables (porter unicode61 tokenizer):
  - fts_blocks:    visible text, thinking, thinking_summary, tool_result blocks
  - fts_tools:     tool_invocations (tool_name, arguments_text, output_text, error_text)
  - fts_artifacts: harness_artifacts (name, relative_path, content_text)

Giant >16 KB raw tool outputs/arguments are truncated to 8 KB (head + tail) inside the
search index while full text remains untouched in session-lake.sqlite.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

from lake.paths import default_fts_db, default_lake_db

DEFAULT_LAKE_DB = default_lake_db()
DEFAULT_FTS_DB = default_fts_db()

SCHEMA_VERSION = '1'
TOOL_TRUNCATE_TRIGGER = 16384
TOOL_TRUNCATE_LIMIT = 8192
TEXT_TRUNCATE_TRIGGER = 65536
TEXT_TRUNCATE_LIMIT = 32768
ARTIFACT_TRUNCATE_TRIGGER = 131072
ARTIFACT_TRUNCATE_LIMIT = 65536
TRUNC_MARKER = '\n... [truncated] ...\n'

INDEXED_BLOCK_KINDS = ('text', 'thinking', 'thinking_summary', 'tool_result')

FTS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fts_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fts_session_state (
    session_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key          TEXT NOT NULL UNIQUE,
    harness              TEXT NOT NULL,
    host                 TEXT NOT NULL,
    project_name         TEXT,
    started_at           TEXT,
    ended_ms             INTEGER,
    turn_count           INTEGER NOT NULL,
    tool_call_count      INTEGER NOT NULL,
    thinking_block_count INTEGER NOT NULL,
    block_count          INTEGER NOT NULL DEFAULT 0,
    tool_count           INTEGER NOT NULL DEFAULT 0,
    indexed_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fts_block_map (
    session_id INTEGER NOT NULL,
    block_id   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fts_tool_map (
    session_id    INTEGER NOT NULL,
    invocation_id INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS fts_artifact_state (
    artifact_id    INTEGER PRIMARY KEY,
    content_sha256 TEXT NOT NULL,
    updated_at     TEXT,
    session_key    TEXT,
    harness        TEXT NOT NULL,
    host           TEXT NOT NULL,
    artifact_kind  TEXT NOT NULL,
    name           TEXT NOT NULL,
    relative_path  TEXT,
    indexed_at     TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_blocks USING fts5(
    session_key UNINDEXED,
    harness UNINDEXED,
    host UNINDEXED,
    project_name UNINDEXED,
    role UNINDEXED,
    origin_kind UNINDEXED,
    block_kind UNINDEXED,
    turn_seq UNINDEXED,
    started_at UNINDEXED,
    content,
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_tools USING fts5(
    session_key UNINDEXED,
    harness UNINDEXED,
    host UNINDEXED,
    project_name UNINDEXED,
    tool_name,
    canonical_tool UNINDEXED,
    is_error UNINDEXED,
    status UNINDEXED,
    arguments_text,
    output_text,
    error_text,
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_artifacts USING fts5(
    artifact_id UNINDEXED,
    harness UNINDEXED,
    host UNINDEXED,
    artifact_kind UNINDEXED,
    name,
    relative_path,
    session_key UNINDEXED,
    content_text,
    tokenize='porter unicode61'
);
"""

MAP_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_fts_block_map_sid ON fts_block_map(session_id);
CREATE INDEX IF NOT EXISTS idx_fts_tool_map_sid ON fts_tool_map(session_id);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def sql_trunc_expr(col: str, trigger: int, limit: int, head_ratio: float) -> str:
    avail = limit - len(TRUNC_MARKER)
    head = int(avail * head_ratio)
    tail = avail - head
    return (
        f"CASE WHEN {col} IS NOT NULL AND length({col}) > {trigger} "
        f"THEN substr({col}, 1, {head}) || char(10) || '... [truncated] ...' || char(10) || substr({col}, -{tail}) "
        f"ELSE {col} END"
    )


def normalize_args_text(s: str | None) -> str:
    if not s:
        return ''
    # Make escaped newlines/tabs inside JSON string values cleanly tokenizable by FTS5.
    if '\\n' in s or '\\t' in s:
        s = s.replace('\\n', '\n').replace('\\t', '\t')
    return s


def open_lake_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise SystemExit(f'Error: session lake database not found: {path}')
    uri = path.resolve().as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True, timeout=60.0)
    conn.execute('PRAGMA query_only = ON;')
    conn.execute('PRAGMA temp_store = MEMORY;')
    conn.execute('PRAGMA cache_size = -262144;')  # 256 MB
    return conn


def open_fts_rw(path: Path, *, bulk: bool) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=60.0, isolation_level=None)
    conn.execute('PRAGMA journal_mode = WAL;')
    conn.execute('PRAGMA temp_store = MEMORY;')
    if bulk:
        conn.execute('PRAGMA synchronous = OFF;')
        conn.execute('PRAGMA cache_size = -524288;')   # 512 MB
        conn.execute('PRAGMA mmap_size = 1073741824;')  # 1 GB
    else:
        conn.execute('PRAGMA synchronous = NORMAL;')
        conn.execute('PRAGMA cache_size = -131072;')   # 128 MB
    conn.executescript(FTS_SCHEMA_SQL)
    return conn


@contextmanager
def txn(conn: sqlite3.Connection):
    conn.execute('BEGIN')
    try:
        yield
        conn.execute('COMMIT')
    except Exception:
        if conn.in_transaction:
            conn.execute('ROLLBACK')
        raise


def get_indexed_counts(fts: sqlite3.Connection) -> tuple[int, int, int, int]:
    sess_n, blocks_n, tools_n = fts.execute(
        'SELECT COUNT(*), COALESCE(SUM(block_count), 0), COALESCE(SUM(tool_count), 0) FROM fts_session_state'
    ).fetchone()
    arts_n = fts.execute('SELECT COUNT(*) FROM fts_artifact_state').fetchone()[0]
    return int(sess_n), int(blocks_n), int(tools_n), int(arts_n)


def load_lake_sessions(lake: sqlite3.Connection) -> dict[str, tuple[Any, ...]]:
    """Return {session_key: (harness, host, project_name, started_at, ended_ms,
                             turn_count, tool_call_count, thinking_block_count)}."""
    rows = lake.execute("""
        SELECT session_key, harness, host, project_name, started_at, ended_ms,
               COALESCE(turn_count, 0), COALESCE(tool_call_count, 0), COALESCE(thinking_block_count, 0)
        FROM sessions
    """).fetchall()
    return {r[0]: r[1:] for r in rows}


def load_lake_artifacts_meta(lake: sqlite3.Connection) -> dict[int, tuple[Any, ...]]:
    """Return {artifact_id: (content_sha256, updated_at, session_key, harness, host,
                             artifact_kind, name, relative_path)}."""
    rows = lake.execute("""
        SELECT artifact_id, content_sha256, updated_at, session_key,
               harness, host, artifact_kind, name, relative_path
        FROM harness_artifacts
    """).fetchall()
    return {r[0]: r[1:] for r in rows}


def block_select_sql(where_clause: str) -> str:
    tool_trunc = sql_trunc_expr('b.text', TOOL_TRUNCATE_TRIGGER, TOOL_TRUNCATE_LIMIT, 0.75)
    text_trunc = sql_trunc_expr('b.text', TEXT_TRUNCATE_TRIGGER, TEXT_TRUNCATE_LIMIT, 0.75)
    return f"""
        SELECT
            b.block_id,
            b.session_key,
            b.kind,
            CASE
                WHEN b.kind = 'tool_result' THEN {tool_trunc}
                ELSE {text_trunc}
            END AS content,
            t.role,
            t.origin_kind,
            t.seq,
            t.timestamp
        FROM blocks b
        JOIN turns t ON t.turn_id = b.turn_id
        WHERE {where_clause}
    """


def tool_select_sql(where_clause: str = '') -> str:
    args_trunc = sql_trunc_expr('arguments_json', TOOL_TRUNCATE_TRIGGER, TOOL_TRUNCATE_LIMIT, 0.85)
    out_trunc = sql_trunc_expr('output_text', TOOL_TRUNCATE_TRIGGER, TOOL_TRUNCATE_LIMIT, 0.75)
    err_trunc = sql_trunc_expr('error_text', TOOL_TRUNCATE_TRIGGER, TOOL_TRUNCATE_LIMIT, 0.50)
    where_sql = f'WHERE {where_clause}' if where_clause else ''
    return f"""
        SELECT
            invocation_id,
            session_key,
            tool_name,
            canonical_tool,
            COALESCE(is_error, 0),
            COALESCE(status, 'unknown'),
            {args_trunc},
            {out_trunc},
            {err_trunc}
        FROM tool_invocations
        {where_sql}
    """


def artifact_select_sql(where_clause: str = '') -> str:
    content_trunc = sql_trunc_expr('content_text', ARTIFACT_TRUNCATE_TRIGGER, ARTIFACT_TRUNCATE_LIMIT, 0.80)
    where_sql = f'WHERE {where_clause}' if where_clause else ''
    return f"""
        SELECT
            artifact_id,
            harness,
            host,
            artifact_kind,
            name,
            relative_path,
            session_key,
            {content_trunc},
            content_sha256,
            updated_at
        FROM harness_artifacts
        {where_sql}
    """


def write_meta(fts: sqlite3.Connection, lake_db: Path, mode: str, elapsed_s: float) -> None:
    now = utc_now_iso()
    sess_n, blocks_n, tools_n, arts_n = get_indexed_counts(fts)
    meta_rows = [
        ('schema_version', SCHEMA_VERSION),
        ('lake_db_path', str(lake_db.resolve())),
        ('last_mode', mode),
        ('last_updated_at', now),
        ('last_elapsed_sec', f'{elapsed_s:.2f}'),
        ('indexed_sessions', str(sess_n)),
        ('fts_blocks_rows', str(blocks_n)),
        ('fts_tools_rows', str(tools_n)),
        ('fts_artifacts_rows', str(arts_n)),
        ('tool_truncate_trigger', str(TOOL_TRUNCATE_TRIGGER)),
        ('tool_truncate_limit', str(TOOL_TRUNCATE_LIMIT)),
    ]
    with txn(fts):
        fts.executemany('INSERT OR REPLACE INTO fts_meta(key, value) VALUES (?, ?)', meta_rows)


def run_full_build(
    lake: sqlite3.Connection,
    fts_db: Path,
    lake_db: Path,
    *,
    batch_size: int,
    optimize: bool,
    quiet: bool,
) -> dict[str, Any]:
    fts_db = fts_db.resolve()
    if fts_db.exists() and fts_db.samefile(lake_db):
        raise ValueError('The search index must be separate from the source lake')
    fts_db.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=fts_db.parent, prefix='.fts-') as staging:
        return _build_index(lake, fts_db, lake_db, Path(staging) / 'index.sqlite',
                            batch_size=batch_size, optimize=optimize, quiet=quiet)


def _build_index(lake, fts_db, lake_db, tmp_db, *, batch_size, optimize, quiet):
    t0 = time.monotonic()

    if not quiet:
        print(f'[fts] Starting full bulk build -> {fts_db}', flush=True)

    fts = open_fts_rw(tmp_db, bulk=True)
    now = utc_now_iso()

    try:
        # 1. Load sessions and populate fts_session_state to get compact integer session_ids.
        t_s = time.monotonic()
        sessions = load_lake_sessions(lake)
        with txn(fts):
            fts.executemany(
                """
                INSERT INTO fts_session_state (
                    session_key, harness, host, project_name, started_at, ended_ms,
                    turn_count, tool_call_count, thinking_block_count,
                    block_count, tool_count, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                """,
                [(sk, *vals, now) for sk, vals in sessions.items()],
            )

        # Map session_key -> (session_id, harness, host, project_name, started_at)
        sess_lookup: dict[str, tuple[int, str, str, str, str]] = {}
        for sid, sk, h, host, proj, sat in fts.execute(
            'SELECT session_id, session_key, harness, host, COALESCE(project_name, ""), COALESCE(started_at, "") '
            'FROM fts_session_state'
        ):
            sess_lookup[sk] = (sid, h, host, proj, sat)
        if not quiet:
            print(f'[fts] Loaded {len(sess_lookup):,} sessions in {time.monotonic() - t_s:.2f}s', flush=True)

        # 2. Stream blocks sequentially (unary + prevents index detour on kind).
        t_b = time.monotonic()
        block_sql = block_select_sql(
            "+b.kind IN ('text', 'thinking', 'thinking_summary', 'tool_result') "
            "AND b.text IS NOT NULL AND b.text != ''"
        )
        cur = lake.execute(block_sql)
        block_batch: list[tuple[Any, ...]] = []
        bmap_batch: list[tuple[int, int]] = []
        block_counts: dict[int, int] = {}
        total_blocks = 0
        skipped_empty = 0

        def flush_blocks() -> None:
            if not block_batch:
                return
            with txn(fts):
                fts.executemany(
                    """
                    INSERT INTO fts_blocks (
                        rowid, session_key, harness, host, project_name,
                        role, origin_kind, block_kind, turn_seq, started_at, content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    block_batch,
                )
                fts.executemany('INSERT INTO fts_block_map(session_id, block_id) VALUES (?, ?)', bmap_batch)
            block_batch.clear()
            bmap_batch.clear()

        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            for block_id, sk, bkind, content, role, origin_kind, turn_seq, turn_ts in rows:
                if not content or not content.strip():
                    skipped_empty += 1
                    continue
                smeta = sess_lookup.get(sk)
                if smeta is None:
                    continue
                sid, harness, host, project_name, sess_started = smeta
                block_batch.append((
                    block_id, sk, harness, host, project_name,
                    role or '', origin_kind or '', bkind, turn_seq,
                    turn_ts or sess_started, content,
                ))
                bmap_batch.append((sid, block_id))
                block_counts[sid] = block_counts.get(sid, 0) + 1
                total_blocks += 1
                if len(block_batch) >= batch_size:
                    flush_blocks()
                    if not quiet and total_blocks % 500_000 < batch_size:
                        elapsed = time.monotonic() - t_b
                        rate = total_blocks / max(elapsed, 0.001)
                        print(f'[fts]   fts_blocks: {total_blocks:,} rows ({rate:,.0f} rows/s)', flush=True)
        flush_blocks()
        if not quiet:
            print(
                f'[fts] Indexed {total_blocks:,} fts_blocks (skipped {skipped_empty:,} whitespace-only) '
                f'in {time.monotonic() - t_b:.1f}s',
                flush=True,
            )

        # 3. Stream tool_invocations sequentially.
        t_t = time.monotonic()
        tcur = lake.execute(tool_select_sql())
        tool_batch: list[tuple[Any, ...]] = []
        tmap_batch: list[tuple[int, int]] = []
        tool_counts: dict[int, int] = {}
        total_tools = 0

        def flush_tools() -> None:
            if not tool_batch:
                return
            with txn(fts):
                fts.executemany(
                    """
                    INSERT INTO fts_tools (
                        rowid, session_key, harness, host, project_name,
                        tool_name, canonical_tool, is_error, status,
                        arguments_text, output_text, error_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    tool_batch,
                )
                fts.executemany('INSERT INTO fts_tool_map(session_id, invocation_id) VALUES (?, ?)', tmap_batch)
            tool_batch.clear()
            tmap_batch.clear()

        while True:
            rows = tcur.fetchmany(batch_size)
            if not rows:
                break
            for inv_id, sk, tname, ctool, is_err, status, args_s, out_s, err_s in rows:
                smeta = sess_lookup.get(sk)
                if smeta is None:
                    continue
                sid, harness, host, project_name, _ = smeta
                args_clean = normalize_args_text(args_s)
                out_clean = out_s or ''
                err_clean = err_s or ''
                tool_batch.append((
                    inv_id, sk, harness, host, project_name,
                    tname or '', ctool or '', int(is_err), status or 'unknown',
                    args_clean, out_clean, err_clean,
                ))
                tmap_batch.append((sid, inv_id))
                tool_counts[sid] = tool_counts.get(sid, 0) + 1
                total_tools += 1
                if len(tool_batch) >= batch_size:
                    flush_tools()
                    if not quiet and total_tools % 500_000 < batch_size:
                        elapsed = time.monotonic() - t_t
                        rate = total_tools / max(elapsed, 0.001)
                        print(f'[fts]   fts_tools: {total_tools:,} rows ({rate:,.0f} rows/s)', flush=True)
        flush_tools()
        if not quiet:
            print(f'[fts] Indexed {total_tools:,} fts_tools in {time.monotonic() - t_t:.1f}s', flush=True)

        # 4. Update per-session indexed block/tool counts.
        with txn(fts):
            fts.executemany(
                'UPDATE fts_session_state SET block_count = ?, tool_count = ? WHERE session_id = ?',
                [(block_counts.get(sid, 0), tool_counts.get(sid, 0), sid) for sid, *_ in sess_lookup.values()],
            )

        # 5. Index harness_artifacts.
        t_a = time.monotonic()
        art_rows = lake.execute(artifact_select_sql()).fetchall()
        fts_art_batch = []
        art_state_batch = []
        for art_id, harness, host, kind, name, rel_path, sk, content, sha, upd in art_rows:
            fts_art_batch.append((
                art_id, art_id, harness or '', host or '', kind or '',
                name or '', rel_path or '', sk or '', content or '',
            ))
            art_state_batch.append((
                art_id, sha or '', upd, sk, harness or '', host or '',
                kind or '', name or '', rel_path, now,
            ))
        with txn(fts):
            fts.executemany(
                """
                INSERT INTO fts_artifacts (
                    rowid, artifact_id, harness, host, artifact_kind,
                    name, relative_path, session_key, content_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                fts_art_batch,
            )
            fts.executemany(
                """
                INSERT INTO fts_artifact_state (
                    artifact_id, content_sha256, updated_at, session_key,
                    harness, host, artifact_kind, name, relative_path, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                art_state_batch,
            )
        total_artifacts = len(fts_art_batch)
        if not quiet:
            print(f'[fts] Indexed {total_artifacts:,} fts_artifacts in {time.monotonic() - t_a:.2f}s', flush=True)

        # 6. Build map indexes for fast incremental updates later.
        t_idx = time.monotonic()
        fts.executescript(MAP_INDEX_SQL)
        if not quiet:
            print(f'[fts] Built incremental map indexes in {time.monotonic() - t_idx:.1f}s', flush=True)

        # 7. Optimize FTS5 segments for fastest query latency.
        if optimize:
            t_opt = time.monotonic()
            if not quiet:
                print('[fts] Optimizing FTS5 indexes...', flush=True)
            with txn(fts):
                for tbl in ('fts_blocks', 'fts_tools', 'fts_artifacts'):
                    fts.execute(f"INSERT INTO {tbl}({tbl}) VALUES('optimize')")
            if not quiet:
                print(f'[fts] FTS5 optimize finished in {time.monotonic() - t_opt:.1f}s', flush=True)

        elapsed_total = time.monotonic() - t0
        write_meta(fts, lake_db, 'full', elapsed_total)

        # Switch to DELETE journal briefly so rename has no lingering -wal/-shm files, then re-enable WAL.
        fts.execute('PRAGMA wal_checkpoint(TRUNCATE);')
        fts.execute('PRAGMA journal_mode = DELETE;')
        fts.execute('PRAGMA synchronous = NORMAL;')
        fts.close()
        fts = None

        # Never discard another connection's journal to force a replacement.
        for suffix in ('-wal', '-journal'):
            journal = Path(str(fts_db) + suffix)
            if journal.exists() and journal.stat().st_size:
                raise ValueError(f'Close and checkpoint the index before rebuilding: {journal}')
        os.replace(tmp_db, fts_db)

        # Re-enable WAL on final file.
        final_conn = sqlite3.connect(str(fts_db), timeout=60.0)
        final_conn.execute('PRAGMA journal_mode = WAL;')
        final_conn.execute('PRAGMA synchronous = NORMAL;')
        final_conn.close()

        size_bytes = fts_db.stat().st_size
        if not quiet:
            print(
                f'[fts] Full build complete in {elapsed_total:.1f}s | '
                f'size={size_bytes / (1024 ** 3):.2f} GiB ({size_bytes:,} bytes) | '
                f'blocks={total_blocks:,} tools={total_tools:,} artifacts={total_artifacts:,}',
                flush=True,
            )
        return {
            'mode': 'full',
            'elapsed_sec': elapsed_total,
            'size_bytes': size_bytes,
            'sessions': len(sess_lookup),
            'fts_blocks': total_blocks,
            'fts_tools': total_tools,
            'fts_artifacts': total_artifacts,
        }
    finally:
        if fts is not None:
            fts.close()


def run_incremental_update(
    lake: sqlite3.Connection,
    fts_db: Path,
    lake_db: Path,
    *,
    optimize: bool,
    quiet: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    fts = open_fts_rw(fts_db, bulk=False)
    fts.executescript(MAP_INDEX_SQL)

    try:
        # 1. Diff sessions.
        lake_sessions = load_lake_sessions(lake)
        fts_sessions: dict[str, tuple[int, tuple[Any, ...]]] = {}
        for row in fts.execute("""
            SELECT session_key, session_id, harness, host, project_name, started_at, ended_ms,
                   turn_count, tool_call_count, thinking_block_count
            FROM fts_session_state
        """):
            fts_sessions[row[0]] = (row[1], row[2:])

        removed_sessions = [sk for sk in fts_sessions if sk not in lake_sessions]
        changed_sessions = [
            sk for sk, vals in lake_sessions.items()
            if sk not in fts_sessions or fts_sessions[sk][1] != vals
        ]

        # 2. Diff artifacts.
        lake_arts = load_lake_artifacts_meta(lake)
        fts_arts: dict[int, tuple[Any, ...]] = {}
        for row in fts.execute("""
            SELECT artifact_id, content_sha256, updated_at, session_key,
                   harness, host, artifact_kind, name, relative_path
            FROM fts_artifact_state
        """):
            fts_arts[row[0]] = row[1:]

        removed_arts = [aid for aid in fts_arts if aid not in lake_arts]
        changed_arts = [
            aid for aid, vals in lake_arts.items()
            if aid not in fts_arts or fts_arts[aid] != vals
        ]

        if not removed_sessions and not changed_sessions and not removed_arts and not changed_arts:
            elapsed = time.monotonic() - t0
            _sess_n, blocks_n, tools_n, arts_n = get_indexed_counts(fts)
            if not quiet:
                print(
                    f'[fts] Up to date (0 sessions, 0 artifacts changed) in {elapsed:.2f}s '
                    f'| totals: blocks={blocks_n:,} tools={tools_n:,} artifacts={arts_n:,}',
                    flush=True,
                )
            return {
                'mode': 'incremental',
                'elapsed_sec': elapsed,
                'sessions_removed': 0,
                'sessions_updated': 0,
                'artifacts_removed': 0,
                'artifacts_updated': 0,
                'fts_blocks': blocks_n,
                'fts_tools': tools_n,
                'fts_artifacts': arts_n,
            }

        if not quiet:
            print(
                f'[fts] Incremental update: sessions(+/~={len(changed_sessions):,}, -={len(removed_sessions):,}), '
                f'artifacts(+/~={len(changed_arts):,}, -={len(removed_arts):,})',
                flush=True,
            )

        now = utc_now_iso()
        block_sql = block_select_sql(
            "b.session_key = ? "
            "AND b.kind IN ('text', 'thinking', 'thinking_summary', 'tool_result') "
            "AND b.text IS NOT NULL AND b.text != ''"
        )
        tool_sql = tool_select_sql('session_key = ?')

        def delete_session_fts(sid: int) -> None:
            fts.execute('DELETE FROM fts_blocks WHERE rowid IN (SELECT block_id FROM fts_block_map WHERE session_id = ?)', (sid,))
            fts.execute('DELETE FROM fts_block_map WHERE session_id = ?', (sid,))
            fts.execute('DELETE FROM fts_tools WHERE rowid IN (SELECT invocation_id FROM fts_tool_map WHERE session_id = ?)', (sid,))
            fts.execute('DELETE FROM fts_tool_map WHERE session_id = ?', (sid,))

        # Apply session removals.
        fts.execute('BEGIN')
        try:
            for sk in removed_sessions:
                sid, _ = fts_sessions[sk]
                delete_session_fts(sid)
                fts.execute('DELETE FROM fts_session_state WHERE session_id = ?', (sid,))

            # Apply session additions & updates.
            blocks_written = 0
            tools_written = 0
            for idx, sk in enumerate(changed_sessions, 1):
                vals = lake_sessions[sk]
                harness, host, project_name, started_at, ended_ms, turn_cnt, tool_cnt, think_cnt = vals
                if sk in fts_sessions:
                    sid, _ = fts_sessions[sk]
                    delete_session_fts(sid)
                    fts.execute(
                        """
                        UPDATE fts_session_state
                        SET harness=?, host=?, project_name=?, started_at=?, ended_ms=?,
                            turn_count=?, tool_call_count=?, thinking_block_count=?, indexed_at=?
                        WHERE session_id=?
                        """,
                        (harness, host, project_name, started_at, ended_ms, turn_cnt, tool_cnt, think_cnt, now, sid),
                    )
                else:
                    cur = fts.execute(
                        """
                        INSERT INTO fts_session_state (
                            session_key, harness, host, project_name, started_at, ended_ms,
                            turn_count, tool_call_count, thinking_block_count, block_count, tool_count, indexed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                        """,
                        (sk, harness, host, project_name, started_at, ended_ms, turn_cnt, tool_cnt, think_cnt, now),
                    )
                    sid = int(cur.lastrowid)

                proj_s = project_name or ''
                sat_s = started_at or ''

                # Blocks for this session.
                b_rows = []
                bm_rows = []
                for block_id, _, bkind, content, role, origin_kind, turn_seq, turn_ts in lake.execute(block_sql, (sk,)):
                    if not content or not content.strip():
                        continue
                    b_rows.append((
                        block_id, sk, harness, host, proj_s,
                        role or '', origin_kind or '', bkind, turn_seq,
                        turn_ts or sat_s, content,
                    ))
                    bm_rows.append((sid, block_id))
                if b_rows:
                    fts.executemany(
                        """
                        INSERT INTO fts_blocks (
                            rowid, session_key, harness, host, project_name,
                            role, origin_kind, block_kind, turn_seq, started_at, content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        b_rows,
                    )
                    fts.executemany('INSERT INTO fts_block_map(session_id, block_id) VALUES (?, ?)', bm_rows)
                    blocks_written += len(b_rows)

                # Tools for this session.
                t_rows = []
                tm_rows = []
                for inv_id, _, tname, ctool, is_err, status, args_s, out_s, err_s in lake.execute(tool_sql, (sk,)):
                    t_rows.append((
                        inv_id, sk, harness, host, proj_s,
                        tname or '', ctool or '', int(is_err), status or 'unknown',
                        normalize_args_text(args_s), out_s or '', err_s or '',
                    ))
                    tm_rows.append((sid, inv_id))
                if t_rows:
                    fts.executemany(
                        """
                        INSERT INTO fts_tools (
                            rowid, session_key, harness, host, project_name,
                            tool_name, canonical_tool, is_error, status,
                            arguments_text, output_text, error_text
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        t_rows,
                    )
                    fts.executemany('INSERT INTO fts_tool_map(session_id, invocation_id) VALUES (?, ?)', tm_rows)
                    tools_written += len(t_rows)

                fts.execute(
                    'UPDATE fts_session_state SET block_count = ?, tool_count = ? WHERE session_id = ?',
                    (len(b_rows), len(t_rows), sid),
                )

                if idx % 200 == 0:
                    fts.execute('COMMIT')
                    fts.execute('BEGIN')

            # Apply artifact removals & updates.
            for aid in removed_arts:
                fts.execute('DELETE FROM fts_artifacts WHERE rowid = ?', (aid,))
                fts.execute('DELETE FROM fts_artifact_state WHERE artifact_id = ?', (aid,))

            if changed_arts:
                # Fetch changed artifacts in chunks of 500.
                for i in range(0, len(changed_arts), 500):
                    chunk = changed_arts[i:i + 500]
                    placeholders = ','.join('?' for _ in chunk)
                    for aid in chunk:
                        if aid in fts_arts:
                            fts.execute('DELETE FROM fts_artifacts WHERE rowid = ?', (aid,))
                            fts.execute('DELETE FROM fts_artifact_state WHERE artifact_id = ?', (aid,))
                    rows = lake.execute(artifact_select_sql(f'artifact_id IN ({placeholders})'), chunk).fetchall()
                    fts.executemany(
                        """
                        INSERT INTO fts_artifacts (
                            rowid, artifact_id, harness, host, artifact_kind,
                            name, relative_path, session_key, content_text
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (aid, aid, h or '', host or '', k or '', n or '', rp or '', sk or '', ct or '')
                            for aid, h, host, k, n, rp, sk, ct, _sha, _upd in rows
                        ],
                    )
                    fts.executemany(
                        """
                        INSERT INTO fts_artifact_state (
                            artifact_id, content_sha256, updated_at, session_key,
                            harness, host, artifact_kind, name, relative_path, indexed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (aid, sha or '', upd, sk, h or '', host or '', k or '', n or '', rp, now)
                            for aid, h, host, k, n, rp, sk, _ct, sha, upd in rows
                        ],
                    )

            fts.execute('COMMIT')
        except Exception:
            if fts.in_transaction:
                fts.execute('ROLLBACK')
            raise

        if optimize or (blocks_written + tools_written) >= 100_000:
            with txn(fts):
                for tbl in ('fts_blocks', 'fts_tools', 'fts_artifacts'):
                    fts.execute(f"INSERT INTO {tbl}({tbl}) VALUES('optimize')")

        elapsed = time.monotonic() - t0
        write_meta(fts, lake_db, 'incremental', elapsed)

        _sess_n, blocks_n, tools_n, arts_n = get_indexed_counts(fts)
        if not quiet:
            print(
                f'[fts] Incremental update done in {elapsed:.2f}s | '
                f'wrote blocks={blocks_written:,} tools={tools_written:,} artifacts={len(changed_arts):,} | '
                f'totals: blocks={blocks_n:,} tools={tools_n:,} artifacts={arts_n:,}',
                flush=True,
            )
        return {
            'mode': 'incremental',
            'elapsed_sec': elapsed,
            'sessions_removed': len(removed_sessions),
            'sessions_updated': len(changed_sessions),
            'artifacts_removed': len(removed_arts),
            'artifacts_updated': len(changed_arts),
            'blocks_written': blocks_written,
            'tools_written': tools_written,
            'fts_blocks': blocks_n,
            'fts_tools': tools_n,
            'fts_artifacts': arts_n,
        }
    finally:
        fts.close()


def should_full_build(fts_db: Path, force_rebuild: bool, lake_db: Path) -> bool:
    if not fts_db.exists() or fts_db.stat().st_size == 0:
        return True
    try:
        conn = sqlite3.connect(fts_db.resolve().as_uri() + '?mode=ro', uri=True, timeout=15.0)
        try:
            row = conn.execute("SELECT value FROM fts_meta WHERE key = 'schema_version'").fetchone()
            source = conn.execute("SELECT value FROM fts_meta WHERE key = 'lake_db_path'").fetchone()
            if not source:
                raise ValueError(f'Index has no source metadata: {fts_db}. Choose a fresh index path.')
            if not force_rebuild and Path(source[0]).resolve() != lake_db.resolve():
                raise ValueError(f'Index belongs to a different lake: {source[0]}. Choose a fresh index path or --rebuild.')
            if force_rebuild or not row or row[0] != SCHEMA_VERSION:
                return True
            cnt = conn.execute('SELECT COUNT(*) FROM fts_session_state').fetchone()[0]
            return cnt == 0
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise ValueError(f'Refusing to replace an unrecognized or unreadable index: {fts_db} ({exc})') from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Build or incrementally update the companion FTS5 search index for session-lake.',
    )
    p.add_argument(
        '--lake-db',
        type=Path,
        default=DEFAULT_LAKE_DB,
        help=f'Path to read-only session-lake.sqlite (default: {DEFAULT_LAKE_DB})',
    )
    p.add_argument(
        '--fts-db',
        type=Path,
        default=DEFAULT_FTS_DB,
        help=f'Path to companion FTS5 SQLite DB (default: {DEFAULT_FTS_DB})',
    )
    p.add_argument('--rebuild', action='store_true', help='Force a clean full rebuild from scratch')
    p.add_argument('--batch-size', type=int, default=50000, help='Rows per batch transaction during full build')
    p.add_argument('--no-optimize', action='store_true', help='Skip FTS5 optimize pass after full build')
    p.add_argument('--optimize', action='store_true', help='Force FTS5 optimize pass even on small incremental update')
    p.add_argument('--quiet', action='store_true', help='Suppress progress messages')
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lake = open_lake_readonly(args.lake_db)
    try:
        if should_full_build(args.fts_db, args.rebuild, args.lake_db):
            run_full_build(
                lake,
                args.fts_db,
                args.lake_db,
                batch_size=args.batch_size,
                optimize=not args.no_optimize,
                quiet=args.quiet,
            )
        else:
            run_incremental_update(
                lake,
                args.fts_db,
                args.lake_db,
                optimize=args.optimize,
                quiet=args.quiet,
            )
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2
    finally:
        lake.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
