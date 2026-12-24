"""Shared data structures, timestamp normalization, and SQLite persistence for session-lake."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from lake.paths import SCHEMA_SQL_PATH
from lake.policy import canonical_host, canonical_tool_name, is_excluded_path, mask_text, project_name_from_cwd
from lake.site_config import site


def parse_timestamp(val: Any) -> tuple[str | None, int | None]:
    """Normalize ISO string, epoch seconds, epoch ms, or epoch ns into (ISO-UTC, epoch_ms)."""
    if val is None or val == '':
        return None, None
    if isinstance(val, (int, float)):
        v = float(val)
        if v <= 0:
            return None, None
        if v > 1e16:  # nanoseconds
            ms = int(v // 1_000_000)
        elif v > 1e11:  # milliseconds
            ms = int(v)
        else:  # seconds
            ms = int(v * 1000)
        try:
            iso = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
            return iso, ms
        except (OSError, OverflowError, ValueError):
            return None, None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None, None
        if s.isdigit():
            return parse_timestamp(int(s))
        try:
            iso_in = s[:-1] + '+00:00' if s.endswith('Z') else s
            dt = datetime.fromisoformat(iso_in)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            ms = int(dt.timestamp() * 1000)
            iso = dt.isoformat(timespec='milliseconds').replace('+00:00', 'Z')
            return iso, ms
        except ValueError:
            return None, None
    return None, None


def make_session_key(harness: str, host: str, native_id: str) -> str:
    return f"{harness}:{canonical_host(host)}:{native_id}"


def safe_json(obj: Any) -> str | None:
    if obj is None:
        return None
    try:
        return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))
    except (TypeError, ValueError):
        return json.dumps(str(obj), ensure_ascii=False)


def int_or_none(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def float_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@dataclass
class BlockRecord:
    ordinal: int
    kind: str
    text: str | None = None
    thinking_kind: str | None = None
    call_id: str | None = None
    tool_name: str | None = None
    media_mime: str | None = None
    media_sha256: str | None = None
    media_bytes: int | None = None
    credential_masked: int = 0
    raw_json: str | None = None


@dataclass
class TurnRecord:
    seq: int
    role: str
    origin_kind: str
    origin_detail: str | None = None
    native_item_id: str | None = None
    parent_item_id: str | None = None
    timestamp: str | None = None
    timestamp_ms: int | None = None
    duration_ms: int | None = None
    sender_session_key: str | None = None
    model: str | None = None
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
    text_preview: str | None = None
    source_line: int | None = None
    blocks: list[BlockRecord] = field(default_factory=list)


@dataclass
class ToolCallRecord:
    call_id: str | None
    tool_name: str
    request_seq: int | None = None
    response_seq: int | None = None
    started_ms: int | None = None
    completed_ms: int | None = None
    duration_ms: int | None = None
    arguments_json: str | None = None
    output_text: str | None = None
    status: str = 'unknown'
    is_error: int = 0
    exit_code: int | None = None
    error_text: str | None = None
    spawned_session_key: str | None = None
    credential_masked: int = 0


@dataclass
class ArtifactRecord:
    harness: str
    host: str
    artifact_kind: str
    name: str
    content_text: str
    source_origin: str
    source_ref: str
    session_key: str | None = None
    cwd: str | None = None
    relative_path: str | None = None
    updated_at: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionBundle:
    harness: str
    host: str
    native_id: str
    source_origin: str
    source_ref: str
    agent_id: str | None = None
    agent_role: str | None = None
    parent_native_id: str | None = None
    parent_session_key: str | None = None
    fork_from_native_id: str | None = None
    fork_from_session_key: str | None = None
    cwd: str | None = None
    title: str | None = None
    model: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    started_ms: int | None = None
    ended_ms: int | None = None
    cost_usd: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    turns: list[TurnRecord] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    links: list[tuple[str, str, str, str | None]] = field(default_factory=list)
    issues: list[tuple[int | None, str, str]] = field(default_factory=list)

    @property
    def session_key(self) -> str:
        return make_session_key(self.harness, self.host, self.native_id)

    def should_exclude(self) -> bool:
        return is_excluded_path(self.cwd)


class IdentityConflict(ValueError):
    """One conversation is about to be filed under a second host name."""


def refuse_identity_conflict(conn: sqlite3.Connection, bundle: SessionBundle) -> None:
    """A new session whose native ID is already filed under another host usually means a host was
    renamed. Only hosts the site config declares `distinct` may hold the same ID."""
    host, distinct = canonical_host(bundle.host), site().distinct_hosts
    for (other,) in conn.execute(
        'SELECT DISTINCT host FROM sessions WHERE harness = ? AND native_id = ? AND host != ?',
        (bundle.harness, bundle.native_id, host),
    ):
        if not {host, other} <= distinct:
            raise IdentityConflict(
                f'{bundle.harness} session {bundle.native_id} is already filed under host {other!r} and now arrives '
                f'as {host!r}. If they are one machine, add an alias under [hosts]; if they are two, list both in '
                f'hosts.distinct. See docs/migration.md.')


class LakeWriter:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(SCHEMA_SQL_PATH.read_text())

    def close(self):
        self.conn.commit()
        self.conn.close()

    def write_session(self, bundle: SessionBundle, *, replace_if_larger: bool = True, check_identity: bool = True) -> bool:
        """Persist a normalized SessionBundle. If an earlier snapshot already inserted this session,
        only replace it when the new version has strictly more turns (or replace_if_larger is True
        and turn count >= existing)."""
        if bundle.should_exclude():
            return False
        skey = bundle.session_key
        existing = self.conn.execute(
            'SELECT turn_count, thinking_block_count FROM sessions WHERE session_key = ?', (skey,)
        ).fetchone()
        new_turns = len(bundle.turns)
        new_thinking = sum(
            1 for t in bundle.turns for b in t.blocks
            if b.kind in ('thinking', 'thinking_summary', 'thinking_redacted')
        )
        if existing is not None:
            old_turns, old_thinking = existing
            if not replace_if_larger:
                return False
            if new_turns < old_turns or (new_turns == old_turns and new_thinking <= old_thinking):
                return False
            # Explicit indexed deletes avoid slow FK cascade scans on large DBs.
            self.conn.execute('DELETE FROM tool_invocations WHERE session_key = ?', (skey,))
            self.conn.execute('DELETE FROM blocks WHERE session_key = ?', (skey,))
            self.conn.execute('DELETE FROM turns WHERE session_key = ?', (skey,))
            self.conn.execute('DELETE FROM sessions WHERE session_key = ?', (skey,))
        elif check_identity:
            refuse_identity_conflict(self.conn, bundle)

        # Compute session rollups from turns & blocks
        timestamps = [t.timestamp_ms for t in bundle.turns if t.timestamp_ms is not None]
        if bundle.started_ms is not None:
            timestamps.append(bundle.started_ms)
        if bundle.ended_ms is not None:
            timestamps.append(bundle.ended_ms)
        started_ms = min(timestamps) if timestamps else None
        ended_ms = max(timestamps) if timestamps else None
        started_at = bundle.started_at or (parse_timestamp(started_ms)[0] if started_ms else None)
        ended_at = bundle.ended_at or (parse_timestamp(ended_ms)[0] if ended_ms else None)
        duration_ms = (ended_ms - started_ms) if (started_ms is not None and ended_ms is not None and ended_ms >= started_ms) else None

        human_cnt = sum(1 for t in bundle.turns if t.origin_kind == 'human')
        relay_cnt = sum(1 for t in bundle.turns if t.origin_kind == 'relay')
        auto_cnt = sum(1 for t in bundle.turns if t.origin_kind == 'automation')
        in_tok = sum(t.input_tokens or 0 for t in bundle.turns)
        out_tok = sum(t.output_tokens or 0 for t in bundle.turns)
        cr_tok = sum(t.cache_read_tokens or 0 for t in bundle.turns)
        cw_tok = sum(t.cache_write_tokens or 0 for t in bundle.turns)
        reas_tok = sum(t.reasoning_tokens or 0 for t in bundle.turns)
        turn_costs = [t.cost_usd for t in bundle.turns if t.cost_usd is not None]
        cost_usd = bundle.cost_usd if bundle.cost_usd is not None else (sum(turn_costs) if turn_costs else None)

        model = bundle.model
        if not model:
            for t in reversed(bundle.turns):
                if t.model:
                    model = t.model
                    break

        title, _ = mask_text(bundle.title)
        parent_key = bundle.parent_session_key
        if not parent_key and bundle.parent_native_id:
            parent_key = make_session_key(bundle.harness, bundle.host, bundle.parent_native_id)
        fork_key = bundle.fork_from_session_key
        if not fork_key and bundle.fork_from_native_id:
            fork_key = make_session_key(bundle.harness, bundle.host, bundle.fork_from_native_id)

        host_norm = canonical_host(bundle.host)
        self.conn.execute("""
            INSERT INTO sessions (
                session_key, harness, host, native_id, agent_id, agent_role,
                parent_session_key, parent_native_id, fork_from_session_key, fork_from_native_id,
                root_session_key, nesting_depth, cwd, project_name, title, model,
                started_at, ended_at, started_ms, ended_ms, duration_ms,
                turn_count, human_message_count, relay_message_count, automation_message_count,
                tool_call_count, thinking_block_count,
                input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
                cost_usd, source_origin, source_ref, meta_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            skey, bundle.harness, host_norm, bundle.native_id, bundle.agent_id, bundle.agent_role,
            parent_key, bundle.parent_native_id, fork_key, bundle.fork_from_native_id,
            skey, 0, bundle.cwd, project_name_from_cwd(bundle.cwd), title, model,
            started_at, ended_at, started_ms, ended_ms, duration_ms,
            new_turns, human_cnt, relay_cnt, auto_cnt,
            len(bundle.tool_calls), new_thinking,
            in_tok, out_tok, cr_tok, cw_tok, reas_tok,
            cost_usd, bundle.source_origin, bundle.source_ref, safe_json(bundle.meta) if bundle.meta else None,
        ))

        seq_to_turn_id: dict[int, int] = {}
        for t in bundle.turns:
            preview = t.text_preview
            if preview is None:
                for b in t.blocks:
                    if b.text and b.kind in ('text', 'thinking', 'thinking_summary', 'error'):
                        preview = b.text[:300]
                        break
            if preview:
                preview, _ = mask_text(preview[:300])
            cur = self.conn.execute("""
                INSERT INTO turns (
                    session_key, seq, native_item_id, parent_item_id,
                    timestamp, timestamp_ms, duration_ms,
                    role, origin_kind, origin_detail, sender_session_key,
                    model, stop_reason,
                    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
                    cost_usd, text_preview, source_line
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                skey, t.seq, t.native_item_id, t.parent_item_id,
                t.timestamp, t.timestamp_ms, t.duration_ms,
                t.role, t.origin_kind, t.origin_detail, t.sender_session_key,
                t.model, t.stop_reason,
                t.input_tokens, t.output_tokens, t.cache_read_tokens, t.cache_write_tokens, t.reasoning_tokens,
                t.cost_usd, preview, t.source_line,
            ))
            tid = cur.lastrowid
            seq_to_turn_id[t.seq] = tid
            if t.blocks:
                block_rows = []
                for b in t.blocks:
                    btxt, masked = mask_text(b.text)
                    braw, rmasked = mask_text(b.raw_json)
                    block_rows.append((
                        skey, tid, b.ordinal, b.kind, btxt, b.thinking_kind,
                        b.call_id, b.tool_name, b.media_mime, b.media_sha256, b.media_bytes,
                        1 if (b.credential_masked or masked or rmasked) else 0, braw,
                    ))
                self.conn.executemany("""
                    INSERT INTO blocks (
                        session_key, turn_id, ordinal, kind, text, thinking_kind,
                        call_id, tool_name, media_mime, media_sha256, media_bytes,
                        credential_masked, raw_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, block_rows)

        if bundle.tool_calls:
            tool_rows = []
            for tc in bundle.tool_calls:
                args_s, m1 = mask_text(tc.arguments_json)
                out_s, m2 = mask_text(tc.output_text)
                err_s, m3 = mask_text(tc.error_text)
                dur = tc.duration_ms
                if dur is None and tc.started_ms is not None and tc.completed_ms is not None and tc.completed_ms >= tc.started_ms:
                    dur = tc.completed_ms - tc.started_ms
                tool_rows.append((
                    skey, tc.call_id, tc.tool_name, canonical_tool_name(tc.tool_name),
                    seq_to_turn_id.get(tc.request_seq) if tc.request_seq is not None else None,
                    seq_to_turn_id.get(tc.response_seq) if tc.response_seq is not None else None,
                    tc.started_ms, tc.completed_ms, dur,
                    args_s, out_s, tc.status, tc.is_error, tc.exit_code, err_s,
                    tc.spawned_session_key,
                    1 if (tc.credential_masked or m1 or m2 or m3) else 0,
                ))
            self.conn.executemany("""
                INSERT INTO tool_invocations (
                    session_key, call_id, tool_name, canonical_tool,
                    request_turn_id, response_turn_id,
                    started_ms, completed_ms, duration_ms,
                    arguments_json, output_text, status, is_error, exit_code, error_text,
                    spawned_session_key, credential_masked
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, tool_rows)

        if parent_key:
            self.conn.execute(
                'INSERT OR IGNORE INTO session_links VALUES (?,?,?,?)',
                (parent_key, skey, 'subagent', None),
            )
        if fork_key:
            self.conn.execute(
                'INSERT OR IGNORE INTO session_links VALUES (?,?,?,?)',
                (fork_key, skey, 'fork', None),
            )
        for pkey, ckey, rel, cid in bundle.links:
            self.conn.execute(
                'INSERT OR IGNORE INTO session_links VALUES (?,?,?,?)',
                (pkey, ckey, rel, cid),
            )
        if bundle.issues:
            self.conn.executemany(
                'INSERT INTO parse_issues(source_origin, source_ref, session_key, line_no, kind, detail) VALUES (?,?,?,?,?,?)',
                [(bundle.source_origin, bundle.source_ref, skey, ln, k, d) for ln, k, d in bundle.issues],
            )
        return True

    def write_artifact(self, art: ArtifactRecord) -> bool:
        if is_excluded_path(art.cwd) or is_excluded_path(art.relative_path):
            return False
        if not art.content_text:
            return False
        text, masked = mask_text(art.content_text)
        raw_bytes = (text or '').encode('utf-8', errors='replace')
        digest = hashlib.sha256(raw_bytes).hexdigest()
        cur = self.conn.execute("""
            INSERT OR IGNORE INTO harness_artifacts (
                harness, host, session_key, project_name, cwd,
                artifact_kind, name, relative_path, content_text,
                content_sha256, byte_size, updated_at, credential_masked,
                source_origin, source_ref, meta_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            art.harness, canonical_host(art.host), art.session_key, project_name_from_cwd(art.cwd), art.cwd,
            art.artifact_kind, art.name, art.relative_path, text,
            digest, len(raw_bytes), art.updated_at, 1 if masked else 0,
            art.source_origin, art.source_ref, safe_json(art.meta) if art.meta else None,
        ))
        return cur.rowcount > 0

    def resolve_session_trees(self):
        """Compute root_session_key and nesting_depth across all sessions."""
        rows = self.conn.execute(
            'SELECT session_key, parent_session_key, fork_from_session_key FROM sessions'
        ).fetchall()
        parents = {k: p for k, p, _ in rows}
        updates = []
        for skey in parents:
            cur = skey
            depth = 0
            seen = {cur}
            while True:
                p = parents.get(cur)
                if not p or p not in parents or p in seen:
                    break
                seen.add(p)
                cur = p
                depth += 1
            updates.append((cur, depth, skey))
        self.conn.executemany(
            'UPDATE sessions SET root_session_key = ?, nesting_depth = ? WHERE session_key = ?',
            updates,
        )
        self.conn.commit()
