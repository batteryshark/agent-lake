#!/usr/bin/env python3
"""Safe Tier-1 Compaction for session-lake.sqlite (read-only source -> isolated output).

Leaves the source session-lake.sqlite strictly read-only (`mode=ro`) and builds an
isolated compacted database with identical schema plus `session_compaction` watermarks.

Tier-1 Safe Mechanical Compaction Policy:
  - Hot window (`--hot-days`, default 7): kept 100% raw.
  - Pinned / memorialized projects (`--pin-projects`): kept 100% raw.
  - Cooled (>hot-days, non-pinned) sessions:
      * 100% preserved untouched: sessions, turns, sources, session_links,
        harness_artifacts, parse_issues, ALL non-tool_result blocks (human text,
        agent replies, visible thinking, thinking summaries, errors, compactions),
        and ALL error tool invocations (`is_error = 1`) + their tool_result blocks.
      * Compacted: non-error `tool_invocations.output_text` & `arguments_json` and
        non-error `blocks.kind = 'tool_result'` exceeding `--max-tool-chars` (default 500)
        replaced with a clean head + `[compacted: N chars]` + tail stub while keeping
        tool_name, canonical_tool, exit_code, status, duration_ms, and turn links.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

from paths import REPO_ROOT, default_lake_db, default_raw_lake_db
from site_config import POLICY_KEY

ROOT = REPO_ROOT
SCHEMA_SQL_PATH = ROOT / 'schema.sql'
DEFAULT_SRC_DB = default_raw_lake_db()
DEFAULT_DST_DB = default_lake_db()

COMPACTION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS compaction_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_compaction (
    session_key           TEXT PRIMARY KEY,
    tier                  TEXT NOT NULL,   -- 'hot_raw', 'pinned_raw', 'tier1_compacted'
    compacted_through_seq INTEGER,         -- highest turn.seq compacted (NULL if raw)
    compacted_at          TEXT NOT NULL
);
"""


def split_schema_tables_and_indexes(schema_sql: str) -> tuple[str, str]:
    """Split schema.sql into (tables_only_sql, indexes_and_views_sql) for fast bulk load."""
    table_stmts: list[str] = []
    post_stmts: list[str] = []
    buf: list[str] = []
    for line in schema_sql.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('--'):
            continue
        buf.append(line)
        if stripped.endswith(';'):
            stmt = '\n'.join(buf).strip()
            buf = []
            up = stmt.upper()
            if up.startswith('PRAGMA '):
                continue
            if up.startswith(('CREATE INDEX', 'CREATE UNIQUE INDEX', 'CREATE VIEW')):
                post_stmts.append(stmt)
            else:
                table_stmts.append(stmt)
    return ('\n\n'.join(table_stmts), '\n\n'.join(post_stmts))


def compact_lake(
    src_db: Path,
    dst_db: Path,
    *,
    hot_days: int = 7,
    pin_projects: list[str] | None = None,
    max_tool_chars: int = 500,
    head_chars: int = 300,
    tail_chars: int = 150,
    overwrite: bool = False,
) -> dict[str, Any]:
    src_db = src_db.resolve()
    dst_db = dst_db.resolve()
    if src_db == dst_db or (src_db.exists() and dst_db.exists() and src_db.samefile(dst_db)):
        raise ValueError('Refusing to overwrite source database in-place; choose a distinct --dst-db.')
    if not src_db.exists():
        raise FileNotFoundError(f'Source DB not found: {src_db}')
    if dst_db.exists():
        if not overwrite:
            raise FileExistsError(f'Destination DB already exists: {dst_db} (pass --overwrite to replace)')
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst_db.parent, prefix='.compact-') as staging:
        return _compact(src_db, dst_db, Path(staging) / 'compact.sqlite', hot_days,
                        pin_projects, max_tool_chars, head_chars, tail_chars)


def _compact(src_db, dst_db, tmp_db, hot_days, pin_projects, max_tool_chars, head_chars, tail_chars):
    t0 = time.time()
    schema_sql = SCHEMA_SQL_PATH.read_text(encoding='utf-8')
    tables_sql, post_sql = split_schema_tables_and_indexes(schema_sql)

    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')
    pinned = sorted({p.strip().lower() for p in (pin_projects or []) if p.strip()})

    con = sqlite3.connect(str(tmp_db), uri=True)
    try:
        con.execute('PRAGMA journal_mode = OFF')
        con.execute('PRAGMA synchronous = OFF')
        con.execute('PRAGMA foreign_keys = OFF')
        con.execute('PRAGMA temp_store = MEMORY')
        con.execute('PRAGMA cache_size = -262144')  # 256 MiB cache

        con.executescript(tables_sql)
        con.executescript(COMPACTION_SCHEMA_SQL)

        src_uri = src_db.as_uri() + '?mode=ro'
        con.execute('ATTACH DATABASE ? AS src', (src_uri,))

        # Anchor hot window to max timestamp in corpus (or wall clock if corpus is current)
        max_ts_row = con.execute('SELECT MAX(COALESCE(ended_at, started_at)) FROM src.sessions').fetchone()
        anchor_str = (max_ts_row[0] if max_ts_row and max_ts_row[0] else now_iso)[:19]
        try:
            anchor_dt = datetime.fromisoformat(anchor_str).replace(tzinfo=timezone.utc)
        except ValueError:
            anchor_dt = now_utc
        cutoff_iso = (anchor_dt - timedelta(days=hot_days)).strftime('%Y-%m-%dT%H:%M:%SZ')
        print(f'[compact] Source: {src_db} ({src_db.stat().st_size / 1e9:.2f} GB)', flush=True)
        print(f'[compact] Anchor={anchor_dt.strftime("%Y-%m-%dT%H:%M:%SZ")} hot_days={hot_days} cutoff={cutoff_iso} pinned={pinned}', flush=True)

        # 1. Classify sessions into hot_raw / pinned_raw / tier1_compacted
        con.execute('CREATE TEMP TABLE _pinned (proj TEXT PRIMARY KEY)')
        con.executemany('INSERT INTO _pinned VALUES (?)', [(p,) for p in pinned])

        con.execute(
            """
            INSERT INTO session_compaction (session_key, tier, compacted_through_seq, compacted_at)
            SELECT
                s.session_key,
                CASE
                    WHEN LOWER(COALESCE(s.project_name, '')) IN (SELECT proj FROM _pinned) THEN 'pinned_raw'
                    WHEN COALESCE(s.ended_at, s.started_at, '') >= ? THEN 'hot_raw'
                    ELSE 'tier1_compacted'
                END AS tier,
                CASE
                    WHEN LOWER(COALESCE(s.project_name, '')) IN (SELECT proj FROM _pinned) THEN NULL
                    WHEN COALESCE(s.ended_at, s.started_at, '') >= ? THEN NULL
                    ELSE COALESCE((SELECT MAX(t.seq) FROM src.turns t WHERE t.session_key = s.session_key), 0)
                END AS compacted_through_seq,
                ?
            FROM src.sessions s
            """,
            (cutoff_iso, cutoff_iso, now_iso),
        )
        tier_counts = dict(con.execute('SELECT tier, COUNT(*) FROM session_compaction GROUP BY tier').fetchall())
        print(f'[compact] Session tiers: {tier_counts} ({time.time() - t0:.1f}s)', flush=True)

        # Lookup table of cooled session_keys for fast joins
        con.execute("CREATE TEMP TABLE _cooled AS SELECT session_key FROM session_compaction WHERE tier = 'tier1_compacted'")
        con.execute('CREATE UNIQUE INDEX _idx_cooled ON _cooled(session_key)')

        # Lookup table of error tool call_ids & response_turn_ids so we NEVER compact error tool_result blocks
        con.execute(
            """
            CREATE TEMP TABLE _err_calls AS
            SELECT DISTINCT session_key, call_id
            FROM src.tool_invocations
            WHERE COALESCE(is_error, 0) = 1 AND call_id IS NOT NULL
            """
        )
        con.execute('CREATE UNIQUE INDEX _idx_err_calls ON _err_calls(session_key, call_id)')

        con.execute(
            """
            CREATE TEMP TABLE _err_resp_turns AS
            SELECT DISTINCT response_turn_id AS turn_id
            FROM src.tool_invocations
            WHERE COALESCE(is_error, 0) = 1 AND response_turn_id IS NOT NULL
            """
        )
        con.execute('CREATE UNIQUE INDEX _idx_err_resp_turns ON _err_resp_turns(turn_id)')

        # 2. Copy untouched metadata & full-fidelity tables verbatim
        for tbl in ('sources', 'sessions', 'session_links', 'turns', 'harness_artifacts', 'parse_issues'):
            ts = time.time()
            con.execute(f'INSERT INTO main.{tbl} SELECT * FROM src.{tbl}')
            n = con.execute(f'SELECT COUNT(*) FROM main.{tbl}').fetchone()[0]
            print(f'[compact] Copied {tbl:18s} {n:10,d} rows ({time.time() - ts:.1f}s)', flush=True)

        # 3. Copy tool_invocations with Tier-1 mechanical strip on cooled non-error outputs/args > max_tool_chars
        ts = time.time()
        con.execute(
            f"""
            INSERT INTO main.tool_invocations (
                invocation_id, session_key, call_id, tool_name, canonical_tool,
                request_turn_id, response_turn_id, started_ms, completed_ms, duration_ms,
                arguments_json, output_text, status, is_error, exit_code, error_text,
                spawned_session_key, credential_masked
            )
            SELECT
                ti.invocation_id, ti.session_key, ti.call_id, ti.tool_name, ti.canonical_tool,
                ti.request_turn_id, ti.response_turn_id, ti.started_ms, ti.completed_ms, ti.duration_ms,
                CASE
                    WHEN c.session_key IS NOT NULL
                         AND COALESCE(ti.is_error, 0) = 0
                         AND ti.arguments_json IS NOT NULL
                         AND LENGTH(ti.arguments_json) > ?
                    THEN SUBSTR(ti.arguments_json, 1, ?) || ' ... [compacted: ' || LENGTH(ti.arguments_json) || ' chars] ... ' || SUBSTR(ti.arguments_json, -?)
                    ELSE ti.arguments_json
                END,
                CASE
                    WHEN c.session_key IS NOT NULL
                         AND COALESCE(ti.is_error, 0) = 0
                         AND ti.output_text IS NOT NULL
                         AND LENGTH(ti.output_text) > ?
                    THEN SUBSTR(ti.output_text, 1, ?) || CHAR(10) || '... [compacted: ' || LENGTH(ti.output_text) || ' chars] ...' || CHAR(10) || SUBSTR(ti.output_text, -?)
                    ELSE ti.output_text
                END,
                ti.status, ti.is_error, ti.exit_code, ti.error_text,
                ti.spawned_session_key, ti.credential_masked
            FROM src.tool_invocations ti
            LEFT JOIN _cooled c ON c.session_key = ti.session_key
            """,
            (max_tool_chars, head_chars, tail_chars, max_tool_chars, head_chars, tail_chars),
        )
        n_ti = con.execute('SELECT COUNT(*) FROM main.tool_invocations').fetchone()[0]
        print(f'[compact] Compacted tool_invocations {n_ti:10,d} rows ({time.time() - ts:.1f}s)', flush=True)

        # 4. Copy blocks with Tier-1 mechanical strip ONLY on cooled non-error kind='tool_result' > max_tool_chars
        ts = time.time()
        con.execute(
            """
            INSERT INTO main.blocks (
                block_id, session_key, turn_id, ordinal, kind, text, thinking_kind,
                call_id, tool_name, media_mime, media_sha256, media_bytes,
                credential_masked, raw_json
            )
            SELECT
                b.block_id, b.session_key, b.turn_id, b.ordinal, b.kind,
                CASE
                    WHEN c.session_key IS NOT NULL
                         AND b.kind = 'tool_result'
                         AND ec.call_id IS NULL
                         AND et.turn_id IS NULL
                         AND b.text IS NOT NULL
                         AND LENGTH(b.text) > ?
                    THEN SUBSTR(b.text, 1, ?) || CHAR(10) || '... [compacted: ' || LENGTH(b.text) || ' chars] ...' || CHAR(10) || SUBSTR(b.text, -?)
                    ELSE b.text
                END,
                b.thinking_kind,
                b.call_id, b.tool_name, b.media_mime, b.media_sha256, b.media_bytes,
                b.credential_masked,
                CASE
                    WHEN c.session_key IS NOT NULL AND b.kind = 'tool_result' AND ec.call_id IS NULL AND et.turn_id IS NULL
                    THEN NULL
                    ELSE b.raw_json
                END
            FROM src.blocks b
            LEFT JOIN _cooled c ON c.session_key = b.session_key
            LEFT JOIN _err_calls ec ON ec.session_key = b.session_key AND ec.call_id = b.call_id
            LEFT JOIN _err_resp_turns et ON et.turn_id = b.turn_id
            """,
            (max_tool_chars, head_chars, tail_chars),
        )
        n_blk = con.execute('SELECT COUNT(*) FROM main.blocks').fetchone()[0]
        print(f'[compact] Compacted blocks           {n_blk:10,d} rows ({time.time() - ts:.1f}s)', flush=True)

        # 5. Exact row conservation check before detaching src
        conservation: dict[str, tuple[int, int]] = {}
        for tbl in ('sources', 'sessions', 'session_links', 'turns', 'blocks', 'tool_invocations', 'harness_artifacts', 'parse_issues'):
            s_cnt = con.execute(f'SELECT COUNT(*) FROM src.{tbl}').fetchone()[0]
            d_cnt = con.execute(f'SELECT COUNT(*) FROM main.{tbl}').fetchone()[0]
            conservation[tbl] = (s_cnt, d_cnt)
            if s_cnt != d_cnt:
                raise RuntimeError(f'Row conservation mismatch on {tbl}: src={s_cnt} != dst={d_cnt}')

        # Verify non-tool_result blocks and error tool invocations are byte-identical
        non_tr_diff = con.execute(
            """
            SELECT COUNT(*) FROM main.blocks mb
            JOIN src.blocks sb ON sb.block_id = mb.block_id
            WHERE mb.kind != 'tool_result' AND COALESCE(mb.text, '') != COALESCE(sb.text, '')
            """
        ).fetchone()[0]
        err_ti_diff = con.execute(
            """
            SELECT COUNT(*) FROM main.tool_invocations mt
            JOIN src.tool_invocations st ON st.invocation_id = mt.invocation_id
            WHERE COALESCE(mt.is_error, 0) = 1
              AND (COALESCE(mt.output_text, '') != COALESCE(st.output_text, '')
                   OR COALESCE(mt.error_text, '') != COALESCE(st.error_text, ''))
            """
        ).fetchone()[0]
        if non_tr_diff != 0 or err_ti_diff != 0:
            raise RuntimeError(f'Fidelity violation: non_tr_diff={non_tr_diff}, err_ti_diff={err_ti_diff}')

        if con.execute("SELECT 1 FROM src.sqlite_master WHERE type='table' AND name='compaction_meta'").fetchone():
            con.execute('INSERT INTO compaction_meta(key, value) '
                        'SELECT key, value FROM src.compaction_meta WHERE key = ?', (POLICY_KEY,))
        con.commit()
        con.execute('DETACH DATABASE src')

        # 6. Rebuild all schema indexes & views
        ts = time.time()
        print('[compact] Creating indexes and views...', flush=True)
        con.executescript(post_sql)
        print(f'[compact] Indexes & views built ({time.time() - ts:.1f}s)', flush=True)

        # 7. Store compaction metadata
        meta_rows = {
            'schema_version': 'tier1-v1',
            'source_db': str(src_db),
            'compacted_at': now_iso,
            'hot_days': str(hot_days),
            'cutoff_iso': cutoff_iso,
            'max_tool_chars': str(max_tool_chars),
            'pinned_projects': json.dumps(pinned),
            'tier_counts': json.dumps(tier_counts),
        }
        con.executemany('INSERT OR REPLACE INTO compaction_meta(key, value) VALUES (?, ?)', list(meta_rows.items()))
        con.commit()

        # Switch back to durable WAL mode and verify integrity
        con.execute('PRAGMA journal_mode = WAL')
        con.execute('PRAGMA synchronous = NORMAL')
        con.execute('PRAGMA foreign_keys = ON')

        ts = time.time()
        quick_ok = con.execute('PRAGMA quick_check').fetchone()[0]
        if quick_ok != 'ok':
            raise RuntimeError(f'PRAGMA quick_check failed: {quick_ok}')
        print(f'[compact] PRAGMA quick_check = ok ({time.time() - ts:.1f}s)', flush=True)
    finally:
        con.close()

    for suffix in ('-wal', '-journal'):
        journal = Path(str(dst_db) + suffix)
        if journal.exists() and journal.stat().st_size:
            raise ValueError(f'Close and checkpoint the destination before replacing it: {journal}')
    tmp_db.replace(dst_db)

    src_bytes = src_db.stat().st_size
    dst_bytes = dst_db.stat().st_size
    pct = 100.0 * (1.0 - dst_bytes / max(1, src_bytes))
    report = {
        'source_db': str(src_db),
        'dest_db': str(dst_db),
        'source_gb': round(src_bytes / 1e9, 3),
        'dest_gb': round(dst_bytes / 1e9, 3),
        'reduction_pct': round(pct, 2),
        'hot_days': hot_days,
        'cutoff_iso': cutoff_iso,
        'max_tool_chars': max_tool_chars,
        'tier_counts': tier_counts,
        'row_conservation': {k: v[0] for k, v in conservation.items()},
        'non_tool_result_diffs': 0,
        'error_tool_diffs': 0,
        'elapsed_s': round(time.time() - t0, 2),
    }
    print(
        f'[compact] DONE in {report["elapsed_s"]}s: '
        f'{report["source_gb"]:.2f} GB -> {report["dest_gb"]:.2f} GB (-{report["reduction_pct"]:.1f}%) | '
        f'0 row loss, 0 non-tool_result diffs, 0 error-tool diffs',
        flush=True,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Build an isolated Tier-1 compacted copy of session-lake.sqlite.')
    ap.add_argument('--src-db', type=Path, default=DEFAULT_SRC_DB)
    ap.add_argument('--dst-db', type=Path, default=DEFAULT_DST_DB)
    ap.add_argument('--hot-days', type=int, default=7, help='Keep sessions active within last N days 100%% raw (default: 7)')
    ap.add_argument('--pin-projects', nargs='*', default=[], help='Project names to keep 100%% raw (memorialized)')
    ap.add_argument('--max-tool-chars', type=int, default=500, help='Compact cooled non-error tool outputs > N chars (default: 500)')
    ap.add_argument('--overwrite', action='store_true', help='Overwrite --dst-db if it already exists')
    ap.add_argument('--json-out', type=Path, default=None, help='Optional path to write JSON compaction report')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = compact_lake(
        args.src_db,
        args.dst_db,
        hot_days=args.hot_days,
        pin_projects=args.pin_projects,
        max_tool_chars=args.max_tool_chars,
        overwrite=args.overwrite,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
