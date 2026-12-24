"""Parser for raw OpenCode SQLite databases (v2 session_v2/session_message/session_part AND v1 session/message/part)."""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Iterator

from lake.policy import classify_user_text, is_excluded_path, strip_opaque
from lake.parsers.common import (
    BlockRecord,
    SessionBundle,
    ToolCallRecord,
    TurnRecord,
    float_or_none,
    int_or_none,
    make_session_key,
    parse_timestamp,
    safe_json,
)


def _extract_part_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and isinstance(item.get('text'), str):
                out.append(item['text'])
        return '\n'.join(out)
    return ''


def _parse_tokens(tok: Any) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    if not isinstance(tok, dict):
        return None, None, None, None, None
    in_t = int_or_none(tok.get('input'))
    out_t = int_or_none(tok.get('output'))
    reas_t = int_or_none(tok.get('reasoning'))
    cache = tok.get('cache') if isinstance(tok.get('cache'), dict) else {}
    cr_t = int_or_none(cache.get('read'))
    cw_t = int_or_none(cache.get('write'))
    return in_t, out_t, cr_t, cw_t, reas_t


def _classify_opencode_origin(mtype: str, data: dict[str, Any], text: str, host: str) -> tuple[str, str, str | None]:
    meta = data.get('metadata') if isinstance(data.get('metadata'), dict) else {}
    chamber = meta.get('openchamber') if isinstance(meta.get('openchamber'), dict) else {}
    if 'promptedBy' in chamber:
        pb = chamber['promptedBy']
        sender = pb.get('sessionID') if isinstance(pb, dict) else (pb if isinstance(pb, str) else None)
        return 'relay', 'openchamber-relay', make_session_key('opencode', host, sender) if sender else None
    src = meta.get('source')
    if mtype == 'synthetic':
        sender = meta.get('childID') or meta.get('sessionID')
        if src in ('subagent', 'openchamber-session', 'openchamber-operator-child'):
            return 'relay', f'opencode-{src}', make_session_key('opencode', host, str(sender)) if sender else None
        return 'automation', f'opencode-synthetic:{src or "harness"}', None
    if mtype == 'system':
        return 'automation', f'opencode-system:{src or "harness"}', None
    if mtype == 'user':
        if src in ('subagent', 'openchamber-relay', 'openchamber-session'):
            sender = meta.get('childID') or meta.get('sessionID')
            return 'relay', f'opencode-{src}', make_session_key('opencode', host, str(sender)) if sender else None
        if src in ('shell', 'alarm', 'timer', 'cron', 'goal', 'watchdog', 'automation'):
            return 'automation', f'opencode-user:{src}', None
        okind, odetail = classify_user_text(text)
        return okind, odetail, None
    if mtype == 'assistant':
        return 'agent', 'opencode-assistant', None
    return 'automation', f'opencode-{mtype}', None


def parse_opencode_sqlite(
    conn: sqlite3.Connection,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> Iterator[SessionBundle]:
    """Yield SessionBundles from an OpenCode SQLite DB (supports both V2 and V1 schemas)."""
    conn.row_factory = sqlite3.Row
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    if {'session_v2', 'session_message'} <= tables:
        yield from _parse_opencode_v2(conn, tables, host=host, source_origin=source_origin, source_ref=source_ref)
    if {'session', 'message'} <= tables:
        yield from _parse_opencode_v1(conn, tables, host=host, source_origin=source_origin, source_ref=source_ref)


def _parse_opencode_v2(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> Iterator[SessionBundle]:
    has_parts = 'session_part' in tables
    s_cols = {r[1] for r in conn.execute('PRAGMA table_info(session_v2)')}
    sessions = conn.execute('SELECT * FROM session_v2').fetchall()

    for s in sessions:
        sid = s['id']
        cwd = s['directory'] if 'directory' in s_cols else None
        if is_excluded_path(cwd):
            continue
        parent_id = s['parent_id'] if 'parent_id' in s_cols else None
        fork_id = s['fork_session_id'] if 'fork_session_id' in s_cols else None
        title = s['title'] if 'title' in s_cols else None
        model = s['model'] if 'model' in s_cols else None
        agent_role = s['agent'] if 'agent' in s_cols else None
        s_iso, s_ms = parse_timestamp(s['time_created'] if 'time_created' in s_cols else None)

        msgs = conn.execute(
            'SELECT id, seq, type, time_created, data FROM session_message WHERE session_id = ? ORDER BY seq',
            (sid,),
        ).fetchall()
        parts_by_msg: dict[str, list[sqlite3.Row]] = {}
        if has_parts:
            for pr in conn.execute(
                'SELECT message_id, ordinal, type, call_id, time_created, data FROM session_part WHERE session_id = ? ORDER BY message_id, ordinal',
                (sid,),
            ):
                parts_by_msg.setdefault(pr['message_id'], []).append(pr)

        turns: list[TurnRecord] = []
        tool_calls: list[ToolCallRecord] = []
        seq_out = 0

        for m in msgs:
            mid = m['id']
            mtype = m['type']
            try:
                mdata = json.loads(m['data']) if isinstance(m['data'], str) else {}
            except ValueError:
                continue
            if not isinstance(mdata, dict):
                continue

            ts_iso, ts_ms = parse_timestamp(m['time_created'])
            mtime = mdata.get('time') if isinstance(mdata.get('time'), dict) else {}
            if ts_ms is None:
                ts_iso, ts_ms = parse_timestamp(mtime.get('created'))
            comp_ms = parse_timestamp(mtime.get('completed'))[1]
            dur_ms = (comp_ms - ts_ms) if (ts_ms and comp_ms and comp_ms >= ts_ms) else None

            m_model = None
            if isinstance(mdata.get('model'), dict):
                pid = mdata['model'].get('providerID')
                mid_m = mdata['model'].get('id')
                m_model = f"{pid}/{mid_m}" if pid and mid_m else mid_m
            elif isinstance(mdata.get('model'), str):
                m_model = mdata['model']

            in_t, out_t, cr_t, cw_t, reas_t = _parse_tokens(mdata.get('tokens'))
            cost_usd = float_or_none(mdata.get('cost'))

            if mtype in ('idle', 'model-switched', 'agent-switched', 'location-switched'):
                if mtype == 'idle' and ('error' in mdata or mdata.get('outcome') == 'failed'):
                    seq_out += 1
                    err = mdata.get('error')
                    etxt = err.get('message') if isinstance(err, dict) else str(err or 'failed')
                    turns.append(TurnRecord(
                        seq=seq_out, role='error', origin_kind='automation', origin_detail='opencode-idle-error',
                        native_item_id=mid, timestamp=ts_iso, timestamp_ms=ts_ms,
                        blocks=[BlockRecord(ordinal=0, kind='error', text=etxt)],
                    ))
                continue

            if mtype == 'compaction':
                seq_out += 1
                summary = mdata.get('summary') or ''
                turns.append(TurnRecord(
                    seq=seq_out, role='compaction', origin_kind='automation', origin_detail='opencode-compaction',
                    native_item_id=mid, timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                    model=m_model, input_tokens=in_t, output_tokens=out_t,
                    cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t, cost_usd=cost_usd,
                    blocks=[BlockRecord(ordinal=0, kind='compaction', text=str(summary) if summary else None)],
                ))
                continue

            blocks: list[BlockRecord] = []
            plain_texts: list[str] = []
            seq_out += 1
            ordinal = 0

            if mtype in ('user', 'synthetic', 'system'):
                txt = mdata.get('text') or ''
                if isinstance(txt, str) and txt:
                    plain_texts.append(txt)
                    blocks.append(BlockRecord(ordinal=ordinal, kind='text', text=txt))
                    ordinal += 1
                for fitem in (mdata.get('files') or []):
                    if isinstance(fitem, dict):
                        blocks.append(BlockRecord(
                            ordinal=ordinal, kind='media',
                            media_mime=str(fitem.get('mime')) if fitem.get('mime') else None,
                            text=str(fitem.get('name')) if fitem.get('name') else None,
                        ))
                        ordinal += 1
            elif mtype == 'assistant':
                # Inline content parts (if any) + separate session_part rows
                raw_parts: list[tuple[str, dict[str, Any], str | None]] = []
                for cp in (mdata.get('content') or []):
                    if isinstance(cp, dict):
                        raw_parts.append((str(cp.get('type') or 'text'), cp, None))
                for pr in parts_by_msg.get(mid, []):
                    try:
                        pd = json.loads(pr['data']) if isinstance(pr['data'], str) else {}
                    except ValueError:
                        continue
                    if isinstance(pd, dict):
                        raw_parts.append((str(pr['type'] or pd.get('type') or ''), pd, pr['call_id']))

                for ptype, pd, row_cid in raw_parts:
                    if ptype == 'text':
                        txt = pd.get('text') or ''
                        if txt:
                            plain_texts.append(txt)
                            blocks.append(BlockRecord(ordinal=ordinal, kind='text', text=txt))
                            ordinal += 1
                    elif ptype == 'reasoning':
                        txt = pd.get('text') or ''
                        if txt:
                            blocks.append(BlockRecord(ordinal=ordinal, kind='thinking', text=txt, thinking_kind='full'))
                        else:
                            blocks.append(BlockRecord(ordinal=ordinal, kind='thinking_redacted', text=None, thinking_kind='encrypted_only'))
                        ordinal += 1
                    elif ptype == 'tool':
                        tname = str(pd.get('name') or 'unknown')
                        if tname == 'openchamber_secret':
                            continue
                        cid = str(row_cid or pd.get('id') or f'{mid}:{ordinal}')
                        state = pd.get('state') if isinstance(pd.get('state'), dict) else {}
                        tmeta = state.get('metadata') if isinstance(state.get('metadata'), dict) else {}
                        ttime = pd.get('time') if isinstance(pd.get('time'), dict) else {}
                        t_start = parse_timestamp(ttime.get('created') or ttime.get('ran'))[1] or ts_ms
                        t_end = parse_timestamp(ttime.get('completed'))[1]
                        args_s = safe_json(strip_opaque(state.get('input')))
                        status = str(state.get('status') or 'unknown')
                        out_txt = _extract_part_text(state.get('content'))
                        err_obj = state.get('error')
                        err_txt = err_obj.get('message') if isinstance(err_obj, dict) else (str(err_obj) if err_obj else None)
                        exit_code = int_or_none(tmeta.get('exit'))
                        is_err = 1 if (status == 'error' or err_txt or (exit_code is not None and exit_code != 0)) else 0
                        spawned = None
                        if tname == 'subagent' and isinstance(tmeta.get('sessionID'), str):
                            spawned = make_session_key('opencode', host, tmeta['sessionID'])

                        blocks.append(BlockRecord(ordinal=ordinal, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                        ordinal += 1
                        if status in ('completed', 'error') or out_txt or err_txt:
                            blocks.append(BlockRecord(ordinal=ordinal, kind='tool_result', text=out_txt or err_txt, call_id=cid, tool_name=tname))
                            ordinal += 1
                        tool_calls.append(ToolCallRecord(
                            call_id=cid, tool_name=tname, request_seq=seq_out,
                            response_seq=(seq_out if status in ('completed', 'error') else None),
                            started_ms=t_start, completed_ms=t_end,
                            arguments_json=args_s, output_text=out_txt, status=status,
                            is_error=is_err, exit_code=exit_code, error_text=err_txt,
                            spawned_session_key=spawned,
                        ))
                if mdata.get('error'):
                    err = mdata['error']
                    etxt = err.get('message') if isinstance(err, dict) else str(err)
                    blocks.append(BlockRecord(ordinal=ordinal, kind='error', text=etxt))
                    ordinal += 1

            if not blocks and in_t is None and out_t is None:
                seq_out -= 1
                continue

            joined = '\n'.join(plain_texts)
            okind, odetail, sender_key = _classify_opencode_origin(mtype, mdata, joined, host)
            role = 'assistant' if mtype == 'assistant' else ('user' if mtype == 'user' else ('system' if mtype in ('system', 'synthetic') else mtype))
            turns.append(TurnRecord(
                seq=seq_out, role=role, origin_kind=okind, origin_detail=odetail,
                native_item_id=mid, timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                sender_session_key=sender_key, model=m_model,
                stop_reason=str(mdata.get('finish')) if mdata.get('finish') else None,
                input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                cost_usd=cost_usd, text_preview=joined[:300] if joined else None,
                blocks=blocks,
            ))

        if not turns:
            continue

        bundle = SessionBundle(
            harness='opencode', host=host, native_id=sid,
            source_origin=source_origin, source_ref=source_ref,
            agent_role=agent_role, parent_native_id=parent_id, fork_from_native_id=fork_id,
            cwd=cwd, title=title, model=model, started_at=s_iso, started_ms=s_ms,
            turns=turns, tool_calls=tool_calls,
        )
        for tc in tool_calls:
            if tc.spawned_session_key:
                bundle.links.append((bundle.session_key, tc.spawned_session_key, 'subagent', tc.call_id))
        yield bundle


def _parse_opencode_v1(
    conn: sqlite3.Connection,
    tables: set[str],
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> Iterator[SessionBundle]:
    """Support older OpenCode V1 `session` / `message` / `part` SQLite tables."""
    has_part = 'part' in tables
    s_cols = {r[1] for r in conn.execute('PRAGMA table_info(session)')}
    for s in conn.execute('SELECT * FROM session'):
        sid = s['id']
        cwd = s['directory'] if 'directory' in s_cols else None
        if is_excluded_path(cwd):
            continue
        parent_id = s['parent_id'] if 'parent_id' in s_cols else None
        title = s['title'] if 'title' in s_cols else None
        s_iso, s_ms = parse_timestamp(s['time_created'] if 'time_created' in s_cols else None)

        msgs = conn.execute(
            'SELECT id, time_created, data FROM message WHERE session_id = ? ORDER BY time_created, id',
            (sid,),
        ).fetchall()
        parts_by_msg: dict[str, list[sqlite3.Row]] = {}
        if has_part:
            for pr in conn.execute(
                'SELECT id, message_id, time_created, data FROM part WHERE session_id = ? ORDER BY time_created, id',
                (sid,),
            ):
                parts_by_msg.setdefault(pr['message_id'], []).append(pr)

        turns: list[TurnRecord] = []
        tool_calls: list[ToolCallRecord] = []
        seq_out = 0

        for m in msgs:
            mid = m['id']
            try:
                mdata = json.loads(m['data']) if isinstance(m['data'], str) else {}
            except ValueError:
                continue
            if not isinstance(mdata, dict):
                continue
            role = str(mdata.get('role') or 'unknown')
            ts_iso, ts_ms = parse_timestamp(m['time_created'])
            mtime = mdata.get('time') if isinstance(mdata.get('time'), dict) else {}
            comp_ms = parse_timestamp(mtime.get('completed'))[1]
            dur_ms = (comp_ms - ts_ms) if (ts_ms and comp_ms and comp_ms >= ts_ms) else None
            in_t, out_t, cr_t, cw_t, reas_t = _parse_tokens(mdata.get('tokens'))
            cost_usd = float_or_none(mdata.get('cost'))
            m_model = mdata.get('modelID') or (mdata.get('model', {}).get('id') if isinstance(mdata.get('model'), dict) else None)

            blocks: list[BlockRecord] = []
            plain_texts: list[str] = []
            seq_out += 1
            ordinal = 0

            for pr in parts_by_msg.get(mid, []):
                try:
                    pd = json.loads(pr['data']) if isinstance(pr['data'], str) else {}
                except ValueError:
                    continue
                if not isinstance(pd, dict):
                    continue
                ptype = pd.get('type')
                if ptype == 'text':
                    txt = pd.get('text') or ''
                    if txt:
                        plain_texts.append(txt)
                        blocks.append(BlockRecord(ordinal=ordinal, kind='text', text=txt))
                        ordinal += 1
                elif ptype == 'reasoning':
                    txt = pd.get('text') or ''
                    if txt:
                        blocks.append(BlockRecord(ordinal=ordinal, kind='thinking', text=txt, thinking_kind='full'))
                    else:
                        blocks.append(BlockRecord(ordinal=ordinal, kind='thinking_redacted', text=None, thinking_kind='encrypted_only'))
                    ordinal += 1
                elif ptype == 'tool':
                    tname = str(pd.get('tool') or pd.get('name') or 'unknown')
                    if tname == 'openchamber_secret':
                        continue
                    cid = str(pd.get('callID') or pd.get('id') or pr['id'])
                    state = pd.get('state') if isinstance(pd.get('state'), dict) else {}
                    tmeta = state.get('metadata') if isinstance(state.get('metadata'), dict) else {}
                    args_s = safe_json(strip_opaque(state.get('input')))
                    status = str(state.get('status') or 'unknown')
                    out_txt = state.get('output') if isinstance(state.get('output'), str) else _extract_part_text(state.get('content'))
                    err_txt = str(state.get('error')) if state.get('error') else None
                    exit_code = int_or_none(tmeta.get('exit'))
                    is_err = 1 if (status == 'error' or err_txt or (exit_code is not None and exit_code != 0)) else 0
                    blocks.append(BlockRecord(ordinal=ordinal, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                    ordinal += 1
                    if out_txt or err_txt or status in ('completed', 'error'):
                        blocks.append(BlockRecord(ordinal=ordinal, kind='tool_result', text=out_txt or err_txt, call_id=cid, tool_name=tname))
                        ordinal += 1
                    tool_calls.append(ToolCallRecord(
                        call_id=cid, tool_name=tname, request_seq=seq_out,
                        response_seq=(seq_out if status in ('completed', 'error') else None),
                        started_ms=ts_ms, arguments_json=args_s, output_text=out_txt,
                        status=status, is_error=is_err, exit_code=exit_code, error_text=err_txt,
                    ))

            if not blocks and in_t is None and out_t is None:
                seq_out -= 1
                continue
            joined = '\n'.join(plain_texts)
            okind, odetail, sender_key = _classify_opencode_origin(role, mdata, joined, host)
            turns.append(TurnRecord(
                seq=seq_out, role=role, origin_kind=okind, origin_detail=odetail,
                native_item_id=mid, timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
                sender_session_key=sender_key, model=str(m_model) if m_model else None,
                input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                cost_usd=cost_usd, text_preview=joined[:300] if joined else None,
                blocks=blocks,
            ))

        if not turns:
            continue
        yield SessionBundle(
            harness='opencode', host=host, native_id=sid,
            source_origin=source_origin, source_ref=source_ref,
            parent_native_id=parent_id, cwd=cwd, title=title,
            started_at=s_iso, started_ms=s_ms, turns=turns, tool_calls=tool_calls,
        )
