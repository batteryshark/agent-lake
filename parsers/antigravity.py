"""Parser for Antigravity conversation SQLite DBs (format-0 Step protobufs + optional transcript logs)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from policy import classify_user_text, is_excluded_path, strip_opaque
from parsers.common import (
    BlockRecord,
    SessionBundle,
    ToolCallRecord,
    TurnRecord,
    int_or_none,
    make_session_key,
    parse_timestamp,
    safe_json,
)


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data) or (shift == 63 and data[pos] > 1):
            raise ValueError('bad varint')
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError('unterminated varint')


def _pb_fields(data: bytes) -> dict[int, list[Any]]:
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError('expected bytes')
    result: dict[int, list[Any]] = {}
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _varint(data, pos)
        number, wire = tag >> 3, tag & 7
        if not 0 < number < 2**29:
            raise ValueError('bad field number')
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire == 2:
            length, pos = _varint(data, pos)
            value = data[pos:pos + length]
            pos += length
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
            value = None
        else:
            raise ValueError('bad wire type')
        if pos > n:
            raise ValueError('truncated pb')
        result.setdefault(number, []).append(value)
    return result


def _pb_child(msg: dict[int, list[Any]], *path: int) -> dict[int, list[Any]]:
    cur = msg
    for num in path:
        vals = cur.get(num)
        if not vals or not isinstance(vals[-1], (bytes, bytearray)):
            return {}
        cur = _pb_fields(vals[-1])
    return cur


def _pb_text(msg: dict[int, list[Any]], num: int) -> str:
    vals = msg.get(num)
    if not vals or not isinstance(vals[-1], (bytes, bytearray)):
        return ''
    return vals[-1].decode('utf-8', errors='replace')


def _pb_int(msg: dict[int, list[Any]], num: int) -> int:
    vals = msg.get(num)
    if not vals or not isinstance(vals[-1], int):
        return 0
    return vals[-1]


def _pb_workspaces(data: bytes) -> list[str]:
    try:
        blob = _pb_fields(data)
    except ValueError:
        return []
    roots = []
    for item in blob.get(1, ()):
        if isinstance(item, (bytes, bytearray)):
            try:
                u = _pb_text(_pb_fields(item), 1)
                if u:
                    roots.append(u)
            except ValueError:
                pass
    for item in blob.get(7, ()):
        if isinstance(item, (bytes, bytearray)) and b'://' in item:
            roots.append(item.decode('utf-8', errors='replace'))
    return roots


def _pb_call(msg: dict[int, list[Any]]) -> dict[str, Any]:
    raw_args = _pb_text(msg, 3)
    try:
        args = json.loads(raw_args) if raw_args else {}
    except ValueError:
        args = {'raw': raw_args}
    return {'call_id': _pb_text(msg, 1), 'name': _pb_text(msg, 2), 'input': args}


def decode_step_protobuf(kind: int, payload_bytes: bytes, meta_bytes: bytes | None = None, err_bytes: bytes | None = None) -> dict[str, Any]:
    payload = _pb_fields(payload_bytes)
    meta = _pb_fields(meta_bytes) if meta_bytes else _pb_child(payload, 5)
    step: dict[str, Any] = {}
    for fnum, key in ((1, 'created_ns'), (8, 'completed_ns')):
        stamp = _pb_child(meta, fnum)
        if stamp:
            sec = _pb_int(stamp, 1)
            ns = _pb_int(stamp, 2)
            if sec:
                step[key] = sec * 10**9 + ns

    if kind == 14:  # USER_INPUT
        user = _pb_child(payload, 19)
        items = []
        for raw_i in user.get(3, ()):
            if isinstance(raw_i, (bytes, bytearray)):
                try:
                    items.append(_pb_text(_pb_fields(raw_i), 1))
                except ValueError:
                    pass
        step['text'] = _pb_text(user, 2) or ''.join(items) or _pb_text(user, 1)
    elif kind == 15:  # PLANNER_RESPONSE
        planner = _pb_child(payload, 20)
        step['text'] = _pb_text(planner, 8) or _pb_text(planner, 1)
        thought = _pb_text(planner, 3)
        if thought:
            step['thinking'] = thought
        calls = []
        for raw_c in planner.get(7, ()):
            if isinstance(raw_c, (bytes, bytearray)):
                try:
                    calls.append(_pb_call(_pb_fields(raw_c)))
                except ValueError:
                    pass
        step['calls'] = calls
    elif kind == 17:  # ERROR_MESSAGE
        err = _pb_child(payload, 24, 3)
        step['error'] = _pb_text(err, 1) or _pb_text(err, 2)
    elif kind == 23:  # CHECKPOINT / compaction
        step['text'] = _pb_text(_pb_child(payload, 30), 5)
    elif kind == 101:  # SYSTEM_MESSAGE
        msg = _pb_child(payload, 114)
        step['text'] = _pb_text(msg, 1)
        step['message_kind'] = _pb_text(msg, 3)
    elif kind == 132:  # GENERIC / tool_result
        res = _pb_child(payload, 140, 2)
        err = _pb_fields(err_bytes) if err_bytes else _pb_child(payload, 31)
        call_meta = _pb_child(meta, 4)
        if call_meta:
            step.update(_pb_call(call_meta))
        step['output'] = _pb_text(res, 1)
        step['error'] = _pb_text(err, 1) or _pb_text(err, 2)
    return step


def _strip_file_uri(uri: str) -> str:
    if uri.startswith('file:///'):
        p = uri[7:]
        if re.match(r'^/[A-Za-z]:/', p):
            p = p[1:]
        return p
    return uri


def parse_antigravity_db(
    conn: sqlite3.Connection,
    *,
    conversation_id: str,
    host: str,
    source_origin: str,
    source_ref: str,
    summary: dict[str, Any] | None = None,
    log_rows: dict[int, dict[str, Any]] | None = None,
) -> SessionBundle | None:
    conn.row_factory = sqlite3.Row
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'steps' not in tables:
        return None

    workspaces: list[str] = []
    if isinstance(summary, dict) and summary.get('workspace_uris'):
        raw_w = summary['workspace_uris']
        try:
            parsed = json.loads(raw_w) if isinstance(raw_w, str) and raw_w.startswith('[') else [raw_w]
            if isinstance(parsed, list):
                workspaces.extend(str(x) for x in parsed if x)
        except ValueError:
            workspaces.append(str(raw_w))
    if 'trajectory_metadata_blob' in tables:
        for (blob,) in conn.execute("SELECT data FROM trajectory_metadata_blob WHERE id='main'"):
            if isinstance(blob, (bytes, bytearray)):
                workspaces.extend(_pb_workspaces(blob))

    cwd = _strip_file_uri(workspaces[0]) if workspaces else None
    if is_excluded_path(cwd):
        return None

    parent_id = summary.get('parent_conversation_id') if isinstance(summary, dict) else None
    title = summary.get('title') if isinstance(summary, dict) else None
    agent_role = summary.get('agent_name') if isinstance(summary, dict) else None
    s_iso, s_ms = parse_timestamp(summary.get('created_time') if isinstance(summary, dict) else None)

    cols = {r[1] for r in conn.execute('PRAGMA table_info(steps)')}
    select_cols = [c for c in ('idx', 'step_type', 'step_payload', 'step_format', 'status', 'metadata', 'error_details') if c in cols]
    rows = conn.execute(f"SELECT {','.join(select_cols)} FROM steps ORDER BY idx").fetchall()

    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    tool_by_cid: dict[str, ToolCallRecord] = {}
    issues: list[tuple[int | None, str, str]] = []
    seq = 0

    for r in rows:
        idx = r['idx']
        stype = r['step_type']
        sfmt = r['step_format'] if 'step_format' in cols else 0
        if sfmt not in (0, None):
            issues.append((idx, 'unsupported_step_format', f'format={sfmt}'))
            continue
        if stype not in (14, 15, 17, 23, 101, 132):
            continue
        try:
            step = decode_step_protobuf(
                stype,
                r['step_payload'],
                r['metadata'] if 'metadata' in cols else None,
                r['error_details'] if 'error_details' in cols else None,
            )
        except Exception as exc:
            issues.append((idx, 'decode_error', str(exc)[:120]))
            continue

        log = (log_rows or {}).get(idx)
        if isinstance(log, dict):
            if stype == 15 and isinstance(log.get('thinking_summary'), str) and log['thinking_summary']:
                step['thinking_summary'] = log['thinking_summary']
            if stype == 15 and isinstance(log.get('thinking'), str) and log['thinking'] and not step.get('thinking'):
                step['thinking'] = log['thinking']

        ts_iso, ts_ms = parse_timestamp(step.get('created_ns'))
        end_ms = parse_timestamp(step.get('completed_ns'))[1]
        dur_ms = (end_ms - ts_ms) if (ts_ms and end_ms and end_ms >= ts_ms) else None
        seq += 1

        if stype == 14:  # USER_INPUT
            txt = step.get('text') or ''
            m = re.search(r'<USER_REQUEST>\n?(.*?)\n?</USER_REQUEST>', txt, re.S)
            if m:
                txt = m.group(1)
            src = log.get('source') if isinstance(log, dict) else None
            if src and src != 'USER_EXPLICIT':
                okind, odetail = 'automation', f'antigravity-{src}'
            else:
                okind, odetail = classify_user_text(txt)
            turns.append(TurnRecord(
                seq=seq, role='user', origin_kind=okind, origin_detail=odetail,
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                text_preview=txt[:300], source_line=idx,
                blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
            ))
        elif stype == 15:  # PLANNER_RESPONSE
            blocks: list[BlockRecord] = []
            ord_i = 0
            if step.get('thinking'):
                blocks.append(BlockRecord(ordinal=ord_i, kind='thinking', text=step['thinking'], thinking_kind='full'))
                ord_i += 1
            elif step.get('thinking_summary'):
                blocks.append(BlockRecord(ordinal=ord_i, kind='thinking_summary', text=step['thinking_summary'], thinking_kind='summary'))
                ord_i += 1
            if step.get('text'):
                blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=step['text']))
                ord_i += 1
            for n, c in enumerate(step.get('calls') or []):
                cid = c.get('call_id') or f'step{idx}-{n}'
                tname = c.get('name') or 'unknown'
                args_s = safe_json(strip_opaque(c.get('input')))
                blocks.append(BlockRecord(ordinal=ord_i, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                ord_i += 1
                tc = ToolCallRecord(call_id=cid, tool_name=tname, request_seq=seq, started_ms=ts_ms, arguments_json=args_s, status='pending')
                tool_calls.append(tc)
                tool_by_cid[cid] = tc
            if not blocks:
                seq -= 1
                continue
            turns.append(TurnRecord(
                seq=seq, role='assistant', origin_kind='agent', origin_detail='antigravity-planner',
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                text_preview=(step.get('text') or step.get('thinking') or '')[:300], source_line=idx,
                blocks=blocks,
            ))
        elif stype == 132:  # GENERIC tool result
            cid = step.get('call_id') or ''
            out_txt = step.get('output') or ''
            err_txt = step.get('error') or ''
            is_err = 1 if err_txt else 0
            tc = tool_by_cid.get(cid) if cid else None
            tname = (tc.tool_name if tc else None) or step.get('name') or 'unknown'
            if tc is not None:
                tc.response_seq = seq
                tc.completed_ms = end_ms or ts_ms
                tc.output_text = out_txt
                tc.is_error = is_err
                tc.status = 'error' if is_err else 'completed'
                if err_txt:
                    tc.error_text = err_txt
            else:
                tool_calls.append(ToolCallRecord(
                    call_id=cid or None, tool_name=tname, response_seq=seq, completed_ms=end_ms or ts_ms,
                    output_text=out_txt, status='error' if is_err else 'completed', is_error=is_err,
                    error_text=err_txt or None,
                ))
            turns.append(TurnRecord(
                seq=seq, role='tool', origin_kind='tool', origin_detail='antigravity-tool-result',
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                source_line=idx,
                blocks=[BlockRecord(ordinal=0, kind='tool_result', text=out_txt or err_txt, call_id=cid or None, tool_name=tname)],
            ))
        elif stype == 17:
            turns.append(TurnRecord(
                seq=seq, role='error', origin_kind='automation', origin_detail='antigravity-error',
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, source_line=idx,
                blocks=[BlockRecord(ordinal=0, kind='error', text=step.get('error') or 'error')],
            ))
        elif stype == 23:
            turns.append(TurnRecord(
                seq=seq, role='compaction', origin_kind='automation', origin_detail='antigravity-checkpoint',
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, source_line=idx,
                blocks=[BlockRecord(ordinal=0, kind='compaction', text=step.get('text') or '')],
            ))
        elif stype == 101:
            txt = step.get('text') or ''
            mk = step.get('message_kind') or 'system'
            okind = 'relay' if (mk == 'agent_message' or '[Message]' in txt[:120]) else 'automation'
            turns.append(TurnRecord(
                seq=seq, role='system', origin_kind=okind, origin_detail=f'antigravity-system:{mk}',
                native_item_id=str(idx), timestamp=ts_iso, timestamp_ms=ts_ms, source_line=idx,
                blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
            ))

    if not turns:
        return None
    return SessionBundle(
        harness='antigravity', host=host, native_id=conversation_id,
        source_origin=source_origin, source_ref=source_ref,
        agent_role=agent_role, parent_native_id=parent_id or None,
        cwd=cwd, title=title, started_at=s_iso, started_ms=s_ms,
        turns=turns, tool_calls=tool_calls, issues=issues,
    )
