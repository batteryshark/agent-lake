#!/usr/bin/env python3
"""Full historical + ongoing ACap ingestion into one unified SQLite session lake.

Reads strictly read-only from configured restic snapshots, optional legacy databases,
and local/received ACap archives (`~/.local/share/acap/`). Which snapshots and databases to read
is site-specific and comes from [ingest] in the site config; without it only ACap is ingested.

Writes cleanly into the configured session-lake SQLite path (`SESSION_LAKE_RAW_DB`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any

from policy import is_excluded_path
from parsers.common import ArtifactRecord, IdentityConflict, LakeWriter, make_session_key, parse_timestamp
from parsers.claude import parse_claude_jsonl_bytes
from parsers.codex import parse_codex_file_bytes
from parsers.opencode import parse_opencode_sqlite
from parsers.antigravity import parse_antigravity_db
from parsers.orchestra import (
    parse_chief_export_gz_bytes,
    parse_cursor_jsonl_bytes,
    parse_orchestra_jsonl_bytes,
    parse_orchestra_next_db,
)
from parsers.legacy_vault import parse_legacy_cairn_vault
from parsers.acap_ingester import parse_acap_sqlite, parse_acap_artifacts

from paths import default_raw_lake_db
from site_config import INGEST_STAGES, IngestSource, acap_archives, record_policy, require_policy, site

DEFAULT_DB = default_raw_lake_db()
STAGING = Path()  # a private temporary directory beside the target lake, set by main()


def restic_setting(name: str) -> str | None:
    return os.environ.get(f'SESSION_LAKE_{name.upper()}') or site().ingest.get(name)


def restic_cmd() -> list[str]:
    repo, password = restic_setting('restic_repo'), restic_setting('restic_password_file')
    if not repo or not password:
        raise ValueError('restic is not configured: set restic_repo and restic_password_file under [ingest]')
    return [restic_setting('restic_bin') or 'restic', '--no-lock', '--no-cache', '-r', repo, '--password-file', password]


def restic_json(args: list[str]) -> Any:
    return json.loads(subprocess.check_output(restic_cmd() + args))


def restic_restore_files(snap_id: str, paths: list[str], target: Path) -> None:
    """Restore an explicit list of file paths from a restic snapshot into `target`."""
    if not paths:
        return
    inc_file = target.parent / f'.inc-{snap_id}.txt'
    inc_file.write_text('\n'.join(paths) + '\n')
    os.chmod(inc_file, 0o644)  # restic_bin may run as another user
    try:
        restic_restore(snap_id, target, ['--iinclude-file', str(inc_file)])
    finally:
        inc_file.unlink()


def restic_restore(snap_id: str, target: Path, include_args: list[str]) -> None:
    target.mkdir(parents=True)
    other_user = site().ingest.get('restic_other_user')
    if other_user:
        # restic_bin switches user, so that user must be able to write here and we take ownership after.
        os.chmod(STAGING, 0o755)
        os.chmod(target, 0o777)
    proc = subprocess.run(restic_cmd() + ['restore', snap_id, '--target', str(target), *include_args],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if other_user:
        subprocess.run(['sudo', '-n', 'chown', '-R', f'{os.getuid()}:{os.getgid()}', str(target)], check=True)
    if proc.returncode != 0:
        raise RuntimeError(f'restic restore {snap_id} failed: {proc.stderr.decode(errors="replace")[:300]}')
    subprocess.run(['chmod', '-R', 'u+rwX', str(target)], check=True)


def restic_dump_to_file(snap_id: str, remote_path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('wb') as out:
        proc = subprocess.run(restic_cmd() + ['dump', snap_id, remote_path], stdout=out, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f'restic dump {snap_id} {remote_path} failed: {proc.stderr.decode(errors="replace")[:300]}')


def clean_dir(path: Path) -> None:
    if path.is_file():
        path.unlink()
    elif path.exists():
        try:
            shutil.rmtree(path)
        except PermissionError:
            if not site().ingest.get('restic_other_user'):
                raise
            subprocess.run(['sudo', '-n', 'rm', '-rf', str(path)], check=True)


def is_interesting_live_file(p: str) -> str | None:
    """Return category if path is a session file we want to extract from live snapshots."""
    if is_excluded_path(p):
        return None
    pl = p.lower()
    name = Path(pl).name
    if name in ('opencode.db', 'opencode.db-wal', 'opencode.db-shm', 'probe.db', 'probe.db-wal', 'probe.db-shm'):
        return 'opencode_db'
    if name in ('state_5.sqlite', 'state_5.sqlite-wal', 'state_5.sqlite-shm'):
        return 'codex_state'
    if name in ('memories_1.sqlite', 'memories_1.sqlite-wal', 'memories_1.sqlite-shm',
                'goals_1.sqlite', 'goals_1.sqlite-wal', 'goals_1.sqlite-shm'):
        return 'codex_artifact_db'
    if name in ('conversation_summaries.db', 'conversation_summaries.db-wal', 'conversation_summaries.db-shm'):
        return 'antigravity_summary'
    if '/conversations/' in pl and pl.endswith(('.db', '.db-wal', '.db-shm')) and ('antigravity' in pl or '.gemini' in pl):
        return 'antigravity_db'
    if '/brain/' in pl and '/.system_generated/' not in pl and pl.endswith('.md') and ('antigravity' in pl or '.gemini' in pl):
        return 'antigravity_artifact'
    if ('/.claude/projects/' in pl or '/claude-code' in pl) and (pl.endswith('.jsonl') or pl.endswith('.meta.json')):
        return 'claude'
    if '/.claude/' in pl and (('/memory/' in pl and pl.endswith('.md')) or ('/plans/' in pl and pl.endswith('.md')) or ('/workflows/' in pl and pl.endswith('.json'))):
        return 'claude_artifact'
    if ('/.codex/sessions/' in pl or '/.codex/archived_sessions/' in pl) and name.startswith('rollout-') and pl.endswith(('.jsonl', '.jsonl.zst')):
        return 'codex'
    if ('/history/sessions/' in pl or 'chief' in pl) and pl.endswith('.json.gz'):
        return 'chief_gz'
    if '/.orchestra/briefs/' in pl:
        return 'orchestra_brief'
    return None


def load_codex_state(root: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for db_p in root.rglob('state_5.sqlite'):
        try:
            c = sqlite3.connect(db_p.as_uri() + '?mode=ro', uri=True)
            c.row_factory = sqlite3.Row
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'threads' in tables:
                cols = {r[1] for r in c.execute('PRAGMA table_info(threads)')}
                for r in c.execute('SELECT * FROM threads'):
                    d = dict(r)
                    tid = d.get('id')
                    if tid:
                        meta[str(tid)] = {k: d.get(k) for k in ('cwd', 'title', 'name', 'model') if k in cols}
            if 'thread_spawn_edges' in tables:
                for p, ch in c.execute('SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges'):
                    if ch and p:
                        meta.setdefault(str(ch), {})['parent_thread_id'] = str(p)
            c.close()
        except Exception:
            continue
    return meta


def load_antigravity_summaries(root: Path) -> dict[str, dict[str, Any]]:
    sums: dict[str, dict[str, Any]] = {}
    for db_p in root.rglob('conversation_summaries.db'):
        try:
            c = sqlite3.connect(db_p.as_uri() + '?mode=ro', uri=True)
            c.row_factory = sqlite3.Row
            for r in c.execute('SELECT * FROM conversation_summaries'):
                d = dict(r)
                cid = d.get('conversation_id')
                if cid:
                    sums[str(cid)] = d
            c.close()
        except Exception:
            continue
    return sums


def ingest_restored_tree(writer: LakeWriter, root: Path, *, host: str, snap_id: str, source_origin: str = 'restic') -> dict[str, int]:
    counts = defaultdict(int)
    codex_state = load_codex_state(root)
    ag_summaries = load_antigravity_summaries(root)
    batch = 0

    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        rel = '/' + p.relative_to(root).as_posix()
        pl = rel.lower()
        name = p.name.lower()

        try:
            if name in ('opencode.db', 'probe.db'):
                c = sqlite3.connect(p.as_uri() + '?mode=ro', uri=True)
                try:
                    for sb in parse_opencode_sqlite(c, host=host, source_origin=source_origin, source_ref=f'{snap_id}:{rel}'):
                        if writer.write_session(sb):
                            counts['opencode'] += 1
                            batch += 1
                            if batch % 50 == 0:
                                writer.conn.commit()
                    # Also capture OpenCode instruction_entry / instruction_blob artifacts
                    tbls = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if 'instruction_entry' in tbls:
                        for sid_oc, key_oc, val_oc, tc_oc in c.execute('SELECT session_id, key, value, time_created FROM instruction_entry'):
                            if isinstance(val_oc, str) and val_oc.strip():
                                ts_iso, _ = parse_timestamp(tc_oc)
                                if writer.write_artifact(ArtifactRecord(
                                    harness='opencode', host=host, artifact_kind='instruction', name=str(key_oc),
                                    content_text=val_oc, source_origin=source_origin, source_ref=f'{snap_id}:{rel}#instruction_entry',
                                    session_key=make_session_key('opencode', host, str(sid_oc)) if sid_oc else None,
                                    relative_path=str(key_oc), updated_at=ts_iso,
                                )):
                                    counts['artifacts'] += 1
                finally:
                    c.close()

            elif name == 'memories_1.sqlite':
                c = sqlite3.connect(p.as_uri() + '?mode=ro', uri=True)
                c.row_factory = sqlite3.Row
                try:
                    tbls = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if 'stage1_outputs' in tbls:
                        cols = {r[1] for r in c.execute('PRAGMA table_info(stage1_outputs)')}
                        for r in c.execute('SELECT * FROM stage1_outputs'):
                            d = dict(r)
                            tid = d.get('thread_id')
                            txt = d.get('raw_memory') or d.get('rollout_summary') or ''
                            if isinstance(txt, str) and txt.strip():
                                ts_iso, _ = parse_timestamp(d.get('generated_at') or d.get('source_updated_at'))
                                if writer.write_artifact(ArtifactRecord(
                                    harness='codex', host=host, artifact_kind='memory',
                                    name=str(d.get('rollout_slug') or tid or 'memory'),
                                    content_text=txt, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                                    session_key=make_session_key('codex', host, str(tid)) if tid else None,
                                    relative_path=rel, updated_at=ts_iso,
                                )):
                                    counts['artifacts'] += 1
                finally:
                    c.close()

            elif name == 'goals_1.sqlite':
                c = sqlite3.connect(p.as_uri() + '?mode=ro', uri=True)
                c.row_factory = sqlite3.Row
                try:
                    tbls = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if 'thread_goals' in tbls:
                        for r in c.execute('SELECT * FROM thread_goals'):
                            d = dict(r)
                            tid = d.get('thread_id')
                            obj = d.get('objective') or ''
                            if isinstance(obj, str) and obj.strip():
                                ts_iso, _ = parse_timestamp(d.get('updated_at_ms') or d.get('created_at_ms'))
                                if writer.write_artifact(ArtifactRecord(
                                    harness='codex', host=host, artifact_kind='goal',
                                    name=str(d.get('goal_id') or tid or 'goal'),
                                    content_text=obj, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                                    session_key=make_session_key('codex', host, str(tid)) if tid else None,
                                    relative_path=rel, updated_at=ts_iso,
                                    meta={k: d.get(k) for k in ('status', 'token_budget', 'tokens_used') if k in d},
                                )):
                                    counts['artifacts'] += 1
                finally:
                    c.close()

            elif '/brain/' in pl and '/.system_generated/' not in pl and pl.endswith('.md') and ('antigravity' in pl or '.gemini' in pl):
                parts = p.parts
                bidx = [i for i, x in enumerate(parts) if x.lower() == 'brain'][-1]
                cid = parts[bidx + 1] if bidx + 1 < len(parts) else None
                txt = p.read_text(encoding='utf-8', errors='replace')
                if txt.strip():
                    if writer.write_artifact(ArtifactRecord(
                        harness='antigravity', host=host, artifact_kind='brain_artifact', name=p.name,
                        content_text=txt, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                        session_key=make_session_key('antigravity', host, cid) if cid else None,
                        relative_path=rel,
                    )):
                        counts['artifacts'] += 1

            elif '/.claude/' in pl and (('/memory/' in pl and pl.endswith('.md')) or ('/plans/' in pl and pl.endswith('.md')) or ('/workflows/' in pl and pl.endswith('.json'))):
                akind = 'memory' if '/memory/' in pl else ('plan' if '/plans/' in pl else 'workflow_summary')
                txt = p.read_text(encoding='utf-8', errors='replace')
                if txt.strip():
                    if writer.write_artifact(ArtifactRecord(
                        harness='claude', host=host, artifact_kind=akind, name=p.name,
                        content_text=txt, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                        relative_path=rel,
                    )):
                        counts['artifacts'] += 1

            elif '/.orchestra/briefs/' in pl:
                txt = p.read_text(encoding='utf-8', errors='replace')
                if txt.strip():
                    if writer.write_artifact(ArtifactRecord(
                        harness='orchestra', host=host, artifact_kind='brief', name=p.name,
                        content_text=txt, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                        relative_path=rel,
                    )):
                        counts['artifacts'] += 1

            elif ('/.claude/projects/' in pl or '/claude-code' in pl) and pl.endswith('.jsonl'):
                meta_p = p.with_suffix('.meta.json')
                meta_side = None
                if meta_p.is_file():
                    try:
                        meta_side = json.loads(meta_p.read_bytes())
                    except Exception:
                        pass
                sb = parse_claude_jsonl_bytes(
                    p.read_bytes(), host=host, source_origin=source_origin,
                    source_ref=f'{snap_id}:{rel}', meta_sidecar=meta_side,
                )
                if sb and writer.write_session(sb):
                    counts['claude'] += 1
                    batch += 1

            elif ('/.codex/' in pl or 'rollout-' in name) and pl.endswith(('.jsonl', '.jsonl.zst')):
                # Find thread_meta by UUID in filename
                tmeta = None
                for tid, tm in codex_state.items():
                    if tid in name:
                        tmeta = tm
                        break
                sb = parse_codex_file_bytes(
                    p.read_bytes(), host=host, source_origin=source_origin,
                    source_ref=f'{snap_id}:{rel}', thread_meta=tmeta,
                )
                if sb and writer.write_session(sb):
                    counts['codex'] += 1
                    batch += 1

            elif '/conversations/' in pl and pl.endswith('.db') and ('antigravity' in pl or '.gemini' in pl):
                cid = p.stem
                c = sqlite3.connect(p.as_uri() + '?mode=ro', uri=True)
                try:
                    sb = parse_antigravity_db(
                        c, conversation_id=cid, host=host, source_origin=source_origin,
                        source_ref=f'{snap_id}:{rel}', summary=ag_summaries.get(cid),
                    )
                finally:
                    c.close()
                if sb and writer.write_session(sb):
                    counts['antigravity'] += 1
                    batch += 1

            elif '.orchestra' in pl and pl.endswith('.jsonl'):
                sb = parse_orchestra_jsonl_bytes(
                    p.read_bytes(), host=host, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                )
                if sb and writer.write_session(sb):
                    counts['orchestra'] += 1
                    batch += 1

            elif ('/history/sessions/' in pl or 'chief' in pl) and pl.endswith('.json.gz'):
                sb = parse_chief_export_gz_bytes(
                    p.read_bytes(), host=host, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                )
                if sb and writer.write_session(sb):
                    counts['chief_gz'] += 1
                    batch += 1

            elif ('/cursor-' in pl or '/.cursor/' in pl) and pl.endswith('.jsonl'):
                sb = parse_cursor_jsonl_bytes(
                    p.read_bytes(), host=host, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                )
                if sb and writer.write_session(sb):
                    counts['cursor'] += 1
                    batch += 1

            elif ('/cursor-' in pl or '/.cursor/' in pl) and '/plans/' in pl and pl.endswith('.md'):
                txt = p.read_text(encoding='utf-8', errors='replace')
                if txt.strip():
                    if writer.write_artifact(ArtifactRecord(
                        harness='cursor', host=host, artifact_kind='plan', name=p.name,
                        content_text=txt, source_origin=source_origin, source_ref=f'{snap_id}:{rel}',
                        relative_path=rel,
                    )):
                        counts['artifacts'] += 1

            if batch >= 100:
                writer.conn.commit()
                batch = 0
        except IdentityConflict:
            raise
        except Exception as exc:
            counts['errors'] += 1
            writer.conn.execute(
                'INSERT INTO parse_issues(source_origin, source_ref, kind, detail) VALUES (?,?,?,?)',
                (source_origin, f'{snap_id}:{rel}', 'file_error', str(exc)[:240]),
            )

    writer.conn.commit()
    return dict(counts)


def stage_done(writer: LakeWriter, stage_key: str) -> bool:
    row = writer.conn.execute(
        "SELECT 1 FROM sources WHERE source_origin='stage' AND source_path=?", (stage_key,)
    ).fetchone()
    return row is not None


def mark_stage_done(writer: LakeWriter, stage_key: str, host: str = 'all', harness: str = 'all', sessions: int = 0) -> None:
    writer.conn.execute(
        "INSERT OR REPLACE INTO sources(source_origin, snapshot_id, host, harness, source_path, sessions_count) VALUES ('stage', '', ?, ?, ?, ?)",
        (host, harness, stage_key, sessions),
    )
    writer.conn.commit()


def run_stage_live_snapshots(writer: LakeWriter) -> None:
    if stage_done(writer, 'stage_live_snapshots'):
        print('[skip] stage_live_snapshots already complete', flush=True)
        return
    t0 = time.time()
    snaps = restic_json(['snapshots', '--json'])
    live_by_host: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in snaps:
        if s.get('tags') == [site().ingest.get('live_tag') or 'live']:
            live_by_host[s['hostname']].append(s)

    total_written = 0
    for host, hs in sorted(live_by_host.items()):
        hs.sort(key=lambda x: x['time'])
        print(f'\n[live] Scanning {len(hs)} snapshots for host={host}...', flush=True)
        # Map each interesting file path -> (max_size, latest_snap_id_with_max_size)
        best: dict[str, tuple[int, str]] = {}
        db_snaps: dict[str, tuple[int, str]] = {}
        for s in hs:
            sid = s['short_id']
            p = subprocess.Popen(restic_cmd() + ['ls', '--recursive', '--json', sid], stdout=subprocess.PIPE)
            for line in p.stdout:
                n = json.loads(line)
                if n.get('type') != 'file':
                    continue
                fp = n['path']
                cat = is_interesting_live_file(fp)
                if not cat:
                    continue
                sz = n.get('size', 0)
                if cat in ('opencode_db', 'codex_state', 'codex_artifact_db', 'antigravity_summary'):
                    # Always take the latest snapshot for active SQLite DBs + their WAL/SHM together
                    db_snaps[fp] = (sz, sid)
                else:
                    prev = best.get(fp)
                    if prev is None or sz >= prev[0]:
                        best[fp] = (sz, sid)
            if p.wait() != 0:
                # A partial listing would silently skip files and still mark the stage complete.
                raise RuntimeError(f'restic ls {sid} failed with status {p.returncode}')

        # Group by snapshot_id
        by_snap: dict[str, list[str]] = defaultdict(list)
        for fp, (_, sid) in best.items():
            by_snap[sid].append(fp)
        for fp, (_, sid) in db_snaps.items():
            by_snap[sid].append(fp)

        print(f'[live] host={host}: {len(best) + len(db_snaps)} unique files across {len(by_snap)} snapshots to restore', flush=True)
        for sid, flist in sorted(by_snap.items()):
            stage_key = f'live:{host}:{sid}'
            if stage_done(writer, stage_key):
                continue
            target = STAGING / f'live-{host}-{sid}'
            clean_dir(target)
            try:
                restic_restore_files(sid, flist, target)
                c = ingest_restored_tree(writer, target, host=host, snap_id=sid, source_origin='restic')
                cnt = sum(v for k, v in c.items() if k != 'errors')
                total_written += cnt
                print(f'  [{host} {sid}] restored {len(flist)} files -> {c}', flush=True)
                mark_stage_done(writer, stage_key, host=host, sessions=cnt)
            finally:
                clean_dir(target)

    mark_stage_done(writer, 'stage_live_snapshots', sessions=total_written)
    print(f'[live] Done in {time.time() - t0:.1f}s (wrote {total_written} sessions)', flush=True)


def dump_source(src: IngestSource, dest: Path) -> tuple[Path, str]:
    """Return (database file, source_ref). Snapshot files are dumped to `dest`; local ones are read in place."""
    if src.snapshot is None:
        return Path(src.path), src.path
    print(f'  Dumping {src.snapshot}:{src.path}...', flush=True)
    restic_dump_to_file(src.snapshot, src.path, dest)
    return dest, f'{src.snapshot}:{src.path}'


def run_configured_sources(writer: LakeWriter, stage: str) -> None:
    """Ingest the [[ingest.sources]] entries of one stage, each at most once per lake."""
    for number, src in enumerate(s for s in site().ingest_sources if s.stage == stage):
        if stage_done(writer, src.key):
            print(f'[skip] {src.key} already complete', flush=True)
            continue
        t0 = time.time()
        print(f'\n[{stage}] Ingesting {src.key} ({src.kind}, host={src.host})...', flush=True)
        target = STAGING / f'{stage}-{number}'
        try:
            if src.kind == 'tree':
                restic_restore(src.snapshot, target, [a for pat in src.include for a in ('--iinclude', pat)])
                counts = ingest_restored_tree(writer, target, host=src.host, snap_id=src.snapshot, source_origin=src.origin)
                if counts.get('errors'):
                    print(f'[{stage}] {src.key}: {counts["errors"]} file(s) failed; see parse_issues', flush=True)
                cnt = sum(v for k, v in counts.items() if k != 'errors')
            else:
                db, ref = dump_source(src, target)
                # Dumped copies have no WAL; a local database may be live.
                conn = sqlite3.connect(db.as_uri() + '?mode=ro' + ('&immutable=1' if src.snapshot else ''), uri=True)
                try:
                    if src.kind == 'vault-db':
                        bundles = parse_legacy_cairn_vault(conn, default_host=src.host, source_ref=ref)
                    elif src.kind == 'opencode-db':
                        bundles = parse_opencode_sqlite(conn, host=src.host, source_origin=src.origin, source_ref=ref)
                    else:
                        bundles = parse_orchestra_next_db(conn, host=src.host, source_origin=src.origin, source_ref=ref)
                    cnt = 0
                    for sb in bundles:
                        if writer.write_session(sb):
                            cnt += 1
                            if cnt % 50 == 0:
                                writer.conn.commit()
                finally:
                    conn.close()
            writer.conn.commit()
            mark_stage_done(writer, src.key, host=src.host, harness=src.harness, sessions=cnt)
            print(f'[{stage}] {src.key}: wrote {cnt} records in {time.time() - t0:.1f}s', flush=True)
        finally:
            clean_dir(target)


def run_stage_windows_dir(writer: LakeWriter, win_user_root: Path, host: str) -> None:
    """Ingest strictly read-only from mounted Windows user profile (e.g. /mnt/windows/Users/<user>)."""
    sk = f'offline_windows:{host}'
    if stage_done(writer, sk):
        print(f'[skip] {sk} already complete', flush=True)
        return
    t0 = time.time()
    counts = defaultdict(int)
    # Copy SQLite DBs + WAL/SHM to local staging so NTFS stays 100% read-only untouched!
    db_stage = STAGING / 'win-dbs'
    clean_dir(db_stage)
    db_stage.mkdir(parents=True, exist_ok=True)

    def copy_sqlite_bundle(src: Path, subdir: str) -> Path | None:
        if not src.is_file():
            return None
        dst_dir = db_stage / subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for suf in ('', '-wal', '-shm'):
            cand = Path(str(src) + suf)
            if cand.is_file():
                shutil.copy2(cand, dst_dir / cand.name)
        return dst_dir / src.name

    try:
        # 1. Codex state + artifact DBs
        codex_root = win_user_root / '.codex'
        codex_stage = db_stage / 'codex'
        for name in ('state_5.sqlite', 'memories_1.sqlite', 'goals_1.sqlite'):
            copy_sqlite_bundle(codex_root / name, 'codex')
        codex_state = load_codex_state(codex_stage) if codex_stage.exists() else {}

        # 2. Codex memories/goals artifacts
        if (codex_stage / 'memories_1.sqlite').is_file() or (codex_stage / 'goals_1.sqlite').is_file():
            c_art = ingest_restored_tree(writer, codex_stage, host=host, snap_id='win-ntfs', source_origin='offline-windows')
            for k, v in c_art.items():
                counts[k] += v

        # 3. Codex rollout JSONLs directly read-only from NTFS
        batch = 0
        for sub in ('sessions', 'archived_sessions'):
            sdir = codex_root / sub
            if not sdir.is_dir():
                continue
            for p in sorted(sdir.rglob('rollout-*')):
                if not p.is_file() or not p.name.lower().endswith(('.jsonl', '.jsonl.zst')):
                    continue
                rel = '/' + p.relative_to(win_user_root).as_posix()
                tmeta = None
                for tid, tm in codex_state.items():
                    if tid in p.name:
                        tmeta = tm
                        break
                try:
                    sb = parse_codex_file_bytes(
                        p.read_bytes(), host=host, source_origin='offline-windows',
                        source_ref=f'win-ntfs:{rel}', thread_meta=tmeta,
                    )
                    if sb and writer.write_session(sb):
                        counts['codex'] += 1
                        batch += 1
                        if batch % 100 == 0:
                            writer.conn.commit()
                except IdentityConflict:
                    raise
                except Exception as exc:
                    counts['errors'] += 1
                    writer.conn.execute(
                        'INSERT INTO parse_issues(source_origin, source_ref, kind, detail) VALUES (?,?,?,?)',
                        ('offline-windows', f'win-ntfs:{rel}', 'file_error', str(exc)[:240]),
                    )
        writer.conn.commit()
        print(f'[win-ntfs] Codex done: {dict(counts)}', flush=True)

        # 4. Claude projects JSONLs + memories/plans/workflows read-only from NTFS
        claude_root = win_user_root / '.claude'
        if claude_root.is_dir():
            for p in sorted(claude_root.rglob('*')):
                if not p.is_file():
                    continue
                rel = '/' + p.relative_to(win_user_root).as_posix()
                pl = rel.lower()
                try:
                    if '/projects/' in pl and pl.endswith('.jsonl'):
                        meta_p = p.with_suffix('.meta.json')
                        meta_side = None
                        if meta_p.is_file():
                            try:
                                meta_side = json.loads(meta_p.read_bytes())
                            except Exception:
                                pass
                        sb = parse_claude_jsonl_bytes(
                            p.read_bytes(), host=host, source_origin='offline-windows',
                            source_ref=f'win-ntfs:{rel}', meta_sidecar=meta_side,
                        )
                        if sb and writer.write_session(sb):
                            counts['claude'] += 1
                            batch += 1
                            if batch % 100 == 0:
                                writer.conn.commit()
                    elif ('/memory/' in pl and pl.endswith('.md')) or ('/plans/' in pl and pl.endswith('.md')) or ('/workflows/' in pl and pl.endswith('.json')):
                        akind = 'memory' if '/memory/' in pl else ('plan' if '/plans/' in pl else 'workflow_summary')
                        txt = p.read_text(encoding='utf-8', errors='replace')
                        if txt.strip():
                            if writer.write_artifact(ArtifactRecord(
                                harness='claude', host=host, artifact_kind=akind, name=p.name,
                                content_text=txt, source_origin='offline-windows', source_ref=f'win-ntfs:{rel}',
                                relative_path=rel,
                            )):
                                counts['artifacts'] += 1
                except IdentityConflict:
                    raise
                except Exception as exc:
                    counts['errors'] += 1
                    writer.conn.execute(
                        'INSERT INTO parse_issues(source_origin, source_ref, kind, detail) VALUES (?,?,?,?)',
                        ('offline-windows', f'win-ntfs:{rel}', 'file_error', str(exc)[:240]),
                    )
        writer.conn.commit()
        print(f'[win-ntfs] Claude done: {dict(counts)}', flush=True)

        # 5. OpenCode SQLite DB (copy to staging first so WAL replays safely)
        oc_candidates = [
            win_user_root / '.local' / 'share' / 'opencode' / 'opencode.db',
            win_user_root / 'AppData' / 'Roaming' / 'opencode' / 'opencode.db',
            win_user_root / 'AppData' / 'Local' / 'opencode' / 'opencode.db',
        ]
        for idx, cand in enumerate(oc_candidates):
            copied = copy_sqlite_bundle(cand, f'opencode-{idx}')
            if copied:
                print(f'[win-ntfs] Ingesting OpenCode DB {cand} ({copied.stat().st_size / 1e9:.2f} GB)...', flush=True)
                c = sqlite3.connect(copied.as_uri() + '?mode=ro', uri=True)
                try:
                    for sb in parse_opencode_sqlite(c, host=host, source_origin='offline-windows', source_ref=f'win-ntfs:/{cand.relative_to(win_user_root).as_posix()}'):
                        if writer.write_session(sb):
                            counts['opencode'] += 1
                            batch += 1
                            if batch % 50 == 0:
                                writer.conn.commit()
                finally:
                    c.close()
                writer.conn.commit()
        print(f'[win-ntfs] OpenCode done: {dict(counts)}', flush=True)

        # 6. Antigravity DBs & brain artifacts (if present under .gemini/antigravity or .gemini/antigravity-cli)
        for ag_sub in ('.gemini/antigravity', '.gemini/antigravity-cli'):
            ag_root = win_user_root / ag_sub
            if not ag_root.is_dir():
                continue
            sum_copy = copy_sqlite_bundle(ag_root / 'conversation_summaries.db', f'ag-{ag_sub.replace("/", "_")}')
            ag_sums = load_antigravity_summaries(sum_copy.parent) if sum_copy else {}
            conv_dir = ag_root / 'conversations'
            if conv_dir.is_dir():
                for dbp in sorted(conv_dir.glob('*.db')):
                    copied = copy_sqlite_bundle(dbp, f'ag-conv-{ag_sub.replace("/", "_")}')
                    if not copied:
                        continue
                    cid = dbp.stem
                    try:
                        c = sqlite3.connect(copied.as_uri() + '?mode=ro', uri=True)
                        try:
                            sb = parse_antigravity_db(
                                c, conversation_id=cid, host=host, source_origin='offline-windows',
                                source_ref=f'win-ntfs:/{dbp.relative_to(win_user_root).as_posix()}',
                                summary=ag_sums.get(cid),
                            )
                        finally:
                            c.close()
                        if sb and writer.write_session(sb):
                            counts['antigravity'] += 1
                    except IdentityConflict:
                        raise
                    except Exception as exc:
                        counts['errors'] += 1
                        writer.conn.execute(
                            'INSERT INTO parse_issues(source_origin, source_ref, kind, detail) VALUES (?,?,?,?)',
                            ('offline-windows', f'win-ntfs:/{dbp.relative_to(win_user_root).as_posix()}', 'file_error', str(exc)[:240]),
                        )
            brain_dir = ag_root / 'brain'
            if brain_dir.is_dir():
                for mdp in sorted(brain_dir.rglob('*.md')):
                    rel = '/' + mdp.relative_to(win_user_root).as_posix()
                    if '/.system_generated/' in rel.lower():
                        continue
                    parts = mdp.parts
                    bidx = [i for i, x in enumerate(parts) if x.lower() == 'brain'][-1]
                    cid = parts[bidx + 1] if bidx + 1 < len(parts) else None
                    txt = mdp.read_text(encoding='utf-8', errors='replace')
                    if txt.strip():
                        if writer.write_artifact(ArtifactRecord(
                            harness='antigravity', host=host, artifact_kind='brain_artifact', name=mdp.name,
                            content_text=txt, source_origin='offline-windows', source_ref=f'win-ntfs:{rel}',
                            session_key=make_session_key('antigravity', host, cid) if cid else None,
                            relative_path=rel,
                        )):
                            counts['artifacts'] += 1
        writer.conn.commit()

        # 7. Cursor transcripts & plans under .cursor
        cur_root = win_user_root / '.cursor'
        if cur_root.is_dir():
            for p in sorted(cur_root.rglob('*')):
                if not p.is_file():
                    continue
                rel = '/' + p.relative_to(win_user_root).as_posix()
                pl = rel.lower()
                if pl.endswith('.jsonl'):
                    sb = parse_cursor_jsonl_bytes(
                        p.read_bytes(), host=host, source_origin='offline-windows',
                        source_ref=f'win-ntfs:{rel}',
                    )
                    if sb and writer.write_session(sb):
                        counts['cursor'] += 1
                elif '/plans/' in pl and pl.endswith('.md'):
                    txt = p.read_text(encoding='utf-8', errors='replace')
                    if txt.strip():
                        if writer.write_artifact(ArtifactRecord(
                            harness='cursor', host=host, artifact_kind='plan', name=p.name,
                            content_text=txt, source_origin='offline-windows', source_ref=f'win-ntfs:{rel}',
                            relative_path=rel,
                        )):
                            counts['artifacts'] += 1
        writer.conn.commit()

        cnt = sum(v for k, v in counts.items() if k != 'errors')
        mark_stage_done(writer, sk, host=host, harness='all', sessions=cnt)
        print(f'[win-ntfs] All Windows harnesses complete in {time.time() - t0:.1f}s -> {dict(counts)}', flush=True)
    finally:
        clean_dir(db_stage)


def run_stage_acap(writer: LakeWriter) -> None:
    for archive in acap_archives():
        path, host = archive.path, archive.host
        t0 = time.time()
        cnt = 0
        acnt = 0
        for sb in parse_acap_sqlite(path, host=host):
            if writer.write_session(sb):
                cnt += 1
                if cnt % 50 == 0:
                    writer.conn.commit()
        for art in parse_acap_artifacts(path, host=host):
            if writer.write_artifact(art):
                acnt += 1
        writer.conn.commit()
        print(f'[acap] {path} ({host}): wrote/updated {cnt} sessions, {acnt} artifacts in {time.time() - t0:.1f}s', flush=True)


def print_summary(writer: LakeWriter) -> None:
    print('\n==================== SESSION LAKE SUMMARY ====================')
    print('By harness (sessions, child_sessions, turns, human, relay, auto, tools, thinking, in_tok, out_tok, cache_read, reas_tok, cost):')
    for r in writer.conn.execute('SELECT * FROM v_harness_summary'):
        print(' ', r)
    print('\nThinking coverage (harness, kind, thinking_kind, blocks, sessions, total_chars):')
    for r in writer.conn.execute('SELECT * FROM v_thinking_coverage'):
        print(' ', r)
    print('\nSessions by host & harness:')
    for r in writer.conn.execute('SELECT host, harness, COUNT(*), SUM(turn_count) FROM sessions GROUP BY 1,2 ORDER BY 3 DESC'):
        print(' ', r)
    print('\nTop 12 canonical tools (canonical_tool, calls, errors):')
    for r in writer.conn.execute('SELECT canonical_tool, COUNT(*), SUM(is_error) FROM tool_invocations GROUP BY 1 ORDER BY 2 DESC LIMIT 12'):
        print(' ', r)
    print('\nHarness-owned artifacts (harness, artifact_kind, count, total_bytes):')
    for r in writer.conn.execute('SELECT * FROM v_artifact_summary'):
        print(' ', r)
    print('\nDate range:')
    print(' ', writer.conn.execute('SELECT MIN(started_at), MAX(ended_at), COUNT(*) FROM sessions WHERE started_at IS NOT NULL').fetchone())
    print('Parse issues:', writer.conn.execute('SELECT kind, COUNT(*) FROM parse_issues GROUP BY 1').fetchall())
    print('==============================================================')


def main(argv: list[str] | None = None) -> int:
    global STAGING
    stages = ('live', *INGEST_STAGES, 'windows', 'acap')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--db', type=Path, default=DEFAULT_DB, help='Raw lake to write (default: %(default)s)')
    ap.add_argument('--stages', nargs='+', choices=stages, default=None,
                    help='Default: live if restic is configured, the configured sources, then acap')
    ap.add_argument('--windows-user-root', type=Path, default=None, help='Mounted Windows user profile to read')
    ap.add_argument('--windows-host', default=None, help='Host name to file that profile under')
    ap.add_argument('--reset-stage-prefixes', nargs='*', default=[])
    ap.add_argument('--accept-site-policy', action='store_true',
                    help='Accept changed site settings for an existing lake (see MIGRATION.md)')
    args = ap.parse_args(argv)
    db = args.db.expanduser().absolute()

    try:
        chosen = args.stages
        if chosen is None:
            chosen = [*(['live'] if restic_setting('restic_repo') else []), *INGEST_STAGES, 'acap']
        if 'live' in chosen or any(s.snapshot for s in site().ingest_sources if s.stage in chosen):
            restic_cmd()  # fail before touching the lake
        if 'windows' in chosen:
            if not args.windows_user_root or not args.windows_user_root.is_dir():
                raise ValueError('--windows-user-root must point to a mounted Windows user profile')
            if not args.windows_host:
                raise ValueError('--windows-host is required with the windows stage')
        if 'acap' in chosen:
            acap_archives()
        if db.exists():
            with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'sessions'").fetchone():
                    require_policy(conn, accept=args.accept_site_policy)

        writer = LakeWriter(db)
        STAGING = Path(tempfile.mkdtemp(prefix='.staging-', dir=db.parent))
        try:
            record_policy(writer.conn)
            for pfx in args.reset_stage_prefixes:
                writer.conn.execute(
                    "DELETE FROM sources WHERE source_origin='stage' AND (source_path LIKE ? OR source_path = ?)",
                    (pfx + '%', 'stage_live_snapshots' if pfx.startswith('live') else pfx),
                )
            writer.conn.commit()
            for stage in stages:
                if stage not in chosen:
                    continue
                if stage == 'live':
                    run_stage_live_snapshots(writer)
                elif stage == 'windows':
                    run_stage_windows_dir(writer, args.windows_user_root, args.windows_host)
                elif stage == 'acap':
                    run_stage_acap(writer)
                else:
                    run_configured_sources(writer, stage)
            print('\n[trees] Resolving cross-session parent/root trees...', flush=True)
            writer.resolve_session_trees()
            print_summary(writer)
        finally:
            writer.close()
            clean_dir(STAGING)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(f'ingest_all: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
