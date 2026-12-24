"""Parser for historical Cairn SQLite vaults (April–Nov 2026) reading raw_records.raw_zlib directly."""
from __future__ import annotations

import base64
import json
import sqlite3
import zlib
from typing import Any, Iterator

from lake.policy import classify_user_text, is_excluded_path, strip_opaque
from lake.parsers.claude import parse_claude_records
from lake.parsers.codex import parse_codex_records
from lake.parsers.antigravity import decode_step_protobuf
from lake.parsers.common import (
    BlockRecord,
    SessionBundle,
    ToolCallRecord,
    TurnRecord,
    float_or_none,
    int_or_none,
    parse_timestamp,
    safe_json,
)


def _iter_raw_json(conn: sqlite3.Connection, run_id: str) -> Iterator[tuple[int, dict[str, Any]]]:
    for idx, (rec_idx, blob) in enumerate(
        conn.execute('SELECT record_index, raw_zlib FROM raw_records WHERE run_id = ? ORDER BY id', (run_id,)), 1
    ):
        try:
            raw = zlib.decompress(blob)
            obj = json.loads(raw)
            if isinstance(obj, dict):
                yield (rec_idx if isinstance(rec_idx, int) else idx), obj
        except Exception:
            continue


def _parse_vault_opencode_run(conn: sqlite3.Connection, run: sqlite3.Row, parent_nid: str | None, host: str, source_ref: str) -> SessionBundle | None:
    """Parse an OpenCode run stored as Cairn raw_records (SQLite projections OR Orchestra logs)."""
    rid = run['id']
    vendor = run['vendor_run_id'] or rid
    cwd = run['cwd']
    if is_excluded_path(cwd):
        return None
    title = run['title']
    model = run['model']
    s_iso, s_ms = parse_timestamp(run['started_at'])

    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    tool_by_cid: dict[str, ToolCallRecord] = {}
    seq_out = 0

    for rec_idx, native_type, blob in conn.execute(
        'SELECT record_index, native_type, raw_zlib FROM raw_records WHERE run_id = ? ORDER BY id', (rid,)
    ):
        if native_type in ('assistant/chunk', 'stream_event', 'request/header', 'request/context',
                           'session_v2', 'session', 'instruction_state', 'instruction_blob', 'instruction_entry',
                           'event_sequence', 'job'):
            continue
        try:
            obj = json.loads(zlib.decompress(blob))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        # Cairn SQLite projection format: {"table": "session_message"|"message"|"session_part"|"part", "row": {...}, "parts": [...]}
        if 'table' in obj and isinstance(obj.get('row'), dict):
            tbl = obj['table']
            row = obj['row']
            embedded_parts = obj.get('parts') or []
            if tbl in ('session_message', 'message'):
                data = row.get('data')
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except ValueError:
                        data = {}
                if not isinstance(data, dict):
                    continue
                mtype = row.get('type') or data.get('role') or 'unknown'
                if mtype in ('idle', 'model-switched', 'agent-switched', 'location-switched'):
                    continue
                ts_iso, ts_ms = parse_timestamp(row.get('time_created') or (data.get('time') or {}).get('created'))
                tok = data.get('tokens') if isinstance(data.get('tokens'), dict) else {}
                cache = tok.get('cache') if isinstance(tok.get('cache'), dict) else {}
                in_t = int_or_none(tok.get('input'))
                out_t = int_or_none(tok.get('output'))
                reas_t = int_or_none(tok.get('reasoning'))
                cr_t = int_or_none(cache.get('read'))
                cw_t = int_or_none(cache.get('write'))
                cost_usd = float_or_none(data.get('cost'))
                rmod = data.get('modelID') or (data.get('model', {}).get('id') if isinstance(data.get('model'), dict) else None)
                blocks: list[BlockRecord] = []
                plain: list[str] = []
                seq_out += 1
                ord_i = 0

                if mtype in ('user', 'synthetic', 'system') and isinstance(data.get('text'), str) and data['text']:
                    plain.append(data['text'])
                    blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=data['text']))
                    ord_i += 1
                for cp in (data.get('content') or []):
                    if isinstance(cp, dict) and cp.get('type') == 'text' and cp.get('text'):
                        plain.append(cp['text'])
                        blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=cp['text']))
                        ord_i += 1
                    elif isinstance(cp, dict) and cp.get('type') == 'reasoning':
                        txt = cp.get('text') or ''
                        blocks.append(BlockRecord(ordinal=ord_i, kind='thinking' if txt else 'thinking_redacted', text=txt or None, thinking_kind='full' if txt else 'encrypted_only'))
                        ord_i += 1
                for ep in embedded_parts:
                    if not isinstance(ep, dict):
                        continue
                    pd = ep.get('data')
                    if isinstance(pd, str):
                        try:
                            pd = json.loads(pd)
                        except ValueError:
                            pd = {}
                    if not isinstance(pd, dict):
                        continue
                    pt = ep.get('type') or pd.get('type')
                    if pt == 'text' and pd.get('text'):
                        plain.append(pd['text'])
                        blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=pd['text']))
                        ord_i += 1
                    elif pt == 'reasoning':
                        txt = pd.get('text') or ''
                        blocks.append(BlockRecord(ordinal=ord_i, kind='thinking' if txt else 'thinking_redacted', text=txt or None, thinking_kind='full' if txt else 'encrypted_only'))
                        ord_i += 1
                    elif pt == 'tool':
                        tname = str(pd.get('name') or pd.get('tool') or 'unknown')
                        if tname == 'openchamber_secret':
                            continue
                        cid = str(ep.get('call_id') or pd.get('callID') or pd.get('id') or f'{seq_out}:{ord_i}')
                        st = pd.get('state') if isinstance(pd.get('state'), dict) else {}
                        tmeta = st.get('metadata') if isinstance(st.get('metadata'), dict) else {}
                        args_s = safe_json(strip_opaque(st.get('input')))
                        status = str(st.get('status') or 'unknown')
                        out_txt = st.get('output') if isinstance(st.get('output'), str) else '\n'.join(
                            x.get('text', '') for x in (st.get('content') or []) if isinstance(x, dict) and x.get('text')
                        )
                        err_obj = st.get('error')
                        err_txt = err_obj.get('message') if isinstance(err_obj, dict) else (str(err_obj) if err_obj else None)
                        ec = int_or_none(tmeta.get('exit'))
                        is_err = 1 if (status == 'error' or err_txt or (ec is not None and ec != 0)) else 0
                        blocks.append(BlockRecord(ordinal=ord_i, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                        ord_i += 1
                        if out_txt or err_txt or status in ('completed', 'error'):
                            blocks.append(BlockRecord(ordinal=ord_i, kind='tool_result', text=out_txt or err_txt, call_id=cid, tool_name=tname))
                            ord_i += 1
                        tool_calls.append(ToolCallRecord(
                            call_id=cid, tool_name=tname, request_seq=seq_out,
                            response_seq=(seq_out if status in ('completed', 'error') else None),
                            started_ms=ts_ms, arguments_json=args_s, output_text=out_txt,
                            status=status, is_error=is_err, exit_code=ec, error_text=err_txt,
                        ))
                if not blocks and in_t is None and out_t is None:
                    seq_out -= 1
                    continue
                joined = '\n'.join(plain)
                meta = data.get('metadata') if isinstance(data.get('metadata'), dict) else {}
                ch = meta.get('openchamber') if isinstance(meta.get('openchamber'), dict) else {}
                if 'promptedBy' in ch:
                    okind, odetail = 'relay', 'vault-openchamber-relay'
                elif mtype in ('synthetic', 'system'):
                    okind, odetail = 'automation', f'vault-opencode-{mtype}'
                elif mtype == 'user':
                    okind, odetail = classify_user_text(joined)
                elif mtype == 'assistant':
                    okind, odetail = 'agent', 'vault-opencode-assistant'
                else:
                    okind, odetail = 'unknown', f'vault-opencode-{mtype}'
                turns.append(TurnRecord(
                    seq=seq_out, role=('system' if mtype == 'synthetic' else mtype),
                    origin_kind=okind, origin_detail=odetail,
                    native_item_id=str(row.get('id') or rec_idx),
                    timestamp=ts_iso, timestamp_ms=ts_ms, model=str(rmod) if rmod else None,
                    input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                    cost_usd=cost_usd, text_preview=joined[:300] if joined else None,
                    source_line=rec_idx, blocks=blocks,
                ))
            elif tbl in ('session_part', 'part'):
                data = row.get('data')
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except ValueError:
                        data = {}
                if not isinstance(data, dict):
                    continue
                pt = row.get('type') or data.get('type')
                ts_iso, ts_ms = parse_timestamp(row.get('time_created'))
                if pt == 'reasoning':
                    txt = data.get('text') or ''
                    seq_out += 1
                    turns.append(TurnRecord(
                        seq=seq_out, role='assistant', origin_kind='agent', origin_detail='vault-opencode-reasoning',
                        native_item_id=str(row.get('id') or rec_idx), timestamp=ts_iso, timestamp_ms=ts_ms,
                        source_line=rec_idx,
                        blocks=[BlockRecord(ordinal=0, kind='thinking' if txt else 'thinking_redacted', text=txt or None, thinking_kind='full' if txt else 'encrypted_only')],
                    ))
                elif pt == 'text' and data.get('text'):
                    seq_out += 1
                    turns.append(TurnRecord(
                        seq=seq_out, role='assistant', origin_kind='agent', origin_detail='vault-opencode-part-text',
                        native_item_id=str(row.get('id') or rec_idx), timestamp=ts_iso, timestamp_ms=ts_ms,
                        text_preview=data['text'][:300], source_line=rec_idx,
                        blocks=[BlockRecord(ordinal=0, kind='text', text=data['text'])],
                    ))
                elif pt == 'tool':
                    tname = str(data.get('name') or data.get('tool') or 'unknown')
                    if tname == 'openchamber_secret':
                        continue
                    cid = str(row.get('call_id') or data.get('callID') or data.get('id') or f'p:{rec_idx}')
                    st = data.get('state') if isinstance(data.get('state'), dict) else {}
                    tmeta = st.get('metadata') if isinstance(st.get('metadata'), dict) else {}
                    args_s = safe_json(strip_opaque(st.get('input')))
                    status = str(st.get('status') or 'unknown')
                    out_txt = st.get('output') if isinstance(st.get('output'), str) else '\n'.join(
                        x.get('text', '') for x in (st.get('content') or []) if isinstance(x, dict) and x.get('text')
                    )
                    err_obj = st.get('error')
                    err_txt = err_obj.get('message') if isinstance(err_obj, dict) else (str(err_obj) if err_obj else None)
                    ec = int_or_none(tmeta.get('exit'))
                    is_err = 1 if (status == 'error' or err_txt or (ec is not None and ec != 0)) else 0
                    seq_out += 1
                    blocks = [BlockRecord(ordinal=0, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s)]
                    if out_txt or err_txt or status in ('completed', 'error'):
                        blocks.append(BlockRecord(ordinal=1, kind='tool_result', text=out_txt or err_txt, call_id=cid, tool_name=tname))
                    tool_calls.append(ToolCallRecord(
                        call_id=cid, tool_name=tname, request_seq=seq_out,
                        response_seq=(seq_out if status in ('completed', 'error') else None),
                        started_ms=ts_ms, arguments_json=args_s, output_text=out_txt,
                        status=status, is_error=is_err, exit_code=ec, error_text=err_txt,
                    ))
                    turns.append(TurnRecord(
                        seq=seq_out, role='assistant', origin_kind='agent', origin_detail='vault-opencode-part-tool',
                        native_item_id=cid, timestamp=ts_iso, timestamp_ms=ts_ms, source_line=rec_idx, blocks=blocks,
                    ))
        else:
            # Orchestra / OpenCode JSONL event stream format (tool_use, step_finish, text, reasoning, tool/call, tool/result)
            etype = obj.get('type') or native_type or ''
            ts_iso, ts_ms = parse_timestamp(obj.get('timestamp') or obj.get('time'))
            part = obj.get('part') if isinstance(obj.get('part'), dict) else obj
            if etype in ('text', 'assistant/message') and isinstance(part.get('text'), str) and part['text']:
                seq_out += 1
                turns.append(TurnRecord(
                    seq=seq_out, role='assistant', origin_kind='agent', origin_detail=f'vault-stream-{etype}',
                    timestamp=ts_iso, timestamp_ms=ts_ms, text_preview=part['text'][:300], source_line=rec_idx,
                    blocks=[BlockRecord(ordinal=0, kind='text', text=part['text'])],
                ))
            elif etype == 'reasoning' and isinstance(part.get('text'), str):
                seq_out += 1
                turns.append(TurnRecord(
                    seq=seq_out, role='assistant', origin_kind='agent', origin_detail='vault-stream-reasoning',
                    timestamp=ts_iso, timestamp_ms=ts_ms, source_line=rec_idx,
                    blocks=[BlockRecord(ordinal=0, kind='thinking' if part['text'] else 'thinking_redacted', text=part['text'] or None, thinking_kind='full' if part['text'] else 'encrypted_only')],
                ))
            elif etype in ('tool_use', 'tool/call'):
                tname = str(part.get('tool') or part.get('name') or 'unknown')
                cid = str(part.get('callID') or part.get('id') or f's:{rec_idx}')
                st = part.get('state') if isinstance(part.get('state'), dict) else part
                args_s = safe_json(strip_opaque(st.get('input') if 'input' in st else st.get('arguments')))
                out_txt = st.get('output') if isinstance(st.get('output'), str) else None
                status = str(st.get('status') or ('completed' if out_txt is not None else 'pending'))
                is_err = 1 if status == 'error' else 0
                seq_out += 1
                blocks = [BlockRecord(ordinal=0, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s)]
                if out_txt is not None:
                    blocks.append(BlockRecord(ordinal=1, kind='tool_result', text=out_txt, call_id=cid, tool_name=tname))
                tc = ToolCallRecord(
                    call_id=cid, tool_name=tname, request_seq=seq_out,
                    response_seq=(seq_out if out_txt is not None else None),
                    started_ms=ts_ms, arguments_json=args_s, output_text=out_txt, status=status, is_error=is_err,
                )
                tool_calls.append(tc)
                tool_by_cid[cid] = tc
                turns.append(TurnRecord(
                    seq=seq_out, role='assistant', origin_kind='agent', origin_detail=f'vault-stream-{etype}',
                    native_item_id=cid, timestamp=ts_iso, timestamp_ms=ts_ms, source_line=rec_idx, blocks=blocks,
                ))
            elif etype == 'tool/result':
                cid = str(part.get('callID') or part.get('id') or '')
                out_txt = part.get('output') if isinstance(part.get('output'), str) else safe_json(strip_opaque(part.get('result')))
                is_err = 1 if part.get('is_error') or part.get('error') else 0
                tc = tool_by_cid.get(cid)
                seq_out += 1
                if tc:
                    tc.response_seq = seq_out
                    tc.completed_ms = ts_ms
                    tc.output_text = out_txt
                    tc.is_error = is_err
                    tc.status = 'error' if is_err else 'completed'
                turns.append(TurnRecord(
                    seq=seq_out, role='tool', origin_kind='tool', origin_detail='vault-stream-tool-result',
                    native_item_id=cid or f'r:{rec_idx}', timestamp=ts_iso, timestamp_ms=ts_ms, source_line=rec_idx,
                    blocks=[BlockRecord(ordinal=0, kind='tool_result', text=out_txt, call_id=cid or None, tool_name=tc.tool_name if tc else 'unknown')],
                ))
            elif etype in ('step_finish', 'step/end'):
                tok = part.get('tokens') if isinstance(part.get('tokens'), dict) else {}
                if tok and turns and turns[-1].role == 'assistant' and turns[-1].input_tokens is None:
                    cache = tok.get('cache') if isinstance(tok.get('cache'), dict) else {}
                    turns[-1].input_tokens = int_or_none(tok.get('input'))
                    turns[-1].output_tokens = int_or_none(tok.get('output'))
                    turns[-1].cache_read_tokens = int_or_none(cache.get('read'))
                    turns[-1].cache_write_tokens = int_or_none(cache.get('write'))
                    turns[-1].reasoning_tokens = int_or_none(tok.get('reasoning'))
                    turns[-1].cost_usd = float_or_none(part.get('cost'))

    if not turns:
        return None
    harness_name = 'orchestra' if (run['surface'] == 'orchestra' or 'orchestra:' in str(vendor)) else 'opencode'
    return SessionBundle(
        harness=harness_name, host=host, native_id=str(vendor),
        source_origin='legacy-vault', source_ref=f'{source_ref}#{rid}',
        parent_native_id=parent_nid, cwd=cwd, title=title, model=model,
        started_at=s_iso, started_ms=s_ms, turns=turns, tool_calls=tool_calls,
    )


def _parse_vault_antigravity_run(conn: sqlite3.Connection, run: sqlite3.Row, parent_nid: str | None, host: str, source_ref: str) -> SessionBundle | None:
    rid = run['id']
    vendor = run['vendor_run_id'] or rid
    cwd = run['cwd']
    if is_excluded_path(cwd):
        return None
    s_iso, s_ms = parse_timestamp(run['started_at'])
    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    tool_by_cid: dict[str, ToolCallRecord] = {}
    seq = 0
    for rec_idx, blob in conn.execute('SELECT record_index, raw_zlib FROM raw_records WHERE run_id = ? ORDER BY id', (rid,)):
        try:
            j = json.loads(zlib.decompress(blob))
        except Exception:
            continue
        row = j.get('row') if isinstance(j, dict) else None
        if not isinstance(row, dict) or row.get('step_format', 0) != 0:
            continue
        stype = row.get('step_type')
        if stype not in (14, 15, 17, 23, 101, 132):
            continue
        sp = row.get('step_payload')
        if not isinstance(sp, dict) or not isinstance(sp.get('base64'), str):
            continue
        try:
            step = decode_step_protobuf(stype, base64.b64decode(sp['base64']))
        except Exception:
            continue
        ts_iso, ts_ms = parse_timestamp(step.get('created_ns'))
        seq += 1
        if stype == 14:
            txt = step.get('text') or ''
            okind, odetail = classify_user_text(txt)
            turns.append(TurnRecord(
                seq=seq, role='user', origin_kind=okind, origin_detail=odetail,
                native_item_id=str(row.get('idx', rec_idx)), timestamp=ts_iso, timestamp_ms=ts_ms,
                text_preview=txt[:300], source_line=rec_idx,
                blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
            ))
        elif stype == 15:
            blocks = []
            o = 0
            if step.get('thinking'):
                blocks.append(BlockRecord(ordinal=o, kind='thinking', text=step['thinking'], thinking_kind='full'))
                o += 1
            if step.get('text'):
                blocks.append(BlockRecord(ordinal=o, kind='text', text=step['text']))
                o += 1
            for n, c in enumerate(step.get('calls') or []):
                cid = c.get('call_id') or f's{rec_idx}-{n}'
                tname = c.get('name') or 'unknown'
                args_s = safe_json(strip_opaque(c.get('input')))
                blocks.append(BlockRecord(ordinal=o, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                o += 1
                tc = ToolCallRecord(call_id=cid, tool_name=tname, request_seq=seq, started_ms=ts_ms, arguments_json=args_s, status='pending')
                tool_calls.append(tc)
                tool_by_cid[cid] = tc
            if not blocks:
                seq -= 1
                continue
            turns.append(TurnRecord(
                seq=seq, role='assistant', origin_kind='agent', origin_detail='vault-antigravity-planner',
                native_item_id=str(row.get('idx', rec_idx)), timestamp=ts_iso, timestamp_ms=ts_ms,
                text_preview=(step.get('text') or step.get('thinking') or '')[:300], source_line=rec_idx,
                blocks=blocks,
            ))
        elif stype == 132:
            cid = step.get('call_id') or ''
            out_txt = step.get('output') or ''
            err_txt = step.get('error') or ''
            is_err = 1 if err_txt else 0
            tc = tool_by_cid.get(cid)
            tname = (tc.tool_name if tc else None) or step.get('name') or 'unknown'
            if tc:
                tc.response_seq = seq
                tc.completed_ms = ts_ms
                tc.output_text = out_txt
                tc.is_error = is_err
                tc.status = 'error' if is_err else 'completed'
            turns.append(TurnRecord(
                seq=seq, role='tool', origin_kind='tool', origin_detail='vault-antigravity-tool-result',
                native_item_id=str(row.get('idx', rec_idx)), timestamp=ts_iso, timestamp_ms=ts_ms, source_line=rec_idx,
                blocks=[BlockRecord(ordinal=0, kind='tool_result', text=out_txt or err_txt, call_id=cid or None, tool_name=tname)],
            ))
    if not turns:
        return None
    return SessionBundle(
        harness='antigravity', host=host, native_id=str(vendor),
        source_origin='legacy-vault', source_ref=f'{source_ref}#{rid}',
        parent_native_id=parent_nid, cwd=cwd, title=run['title'],
        started_at=s_iso, started_ms=s_ms, turns=turns, tool_calls=tool_calls,
    )


def parse_legacy_cairn_vault(conn: sqlite3.Connection, *, default_host: str, source_ref: str) -> Iterator[SessionBundle]:
    """Stream all runs from a legacy Cairn SQLite vault through our unified parsers."""
    conn.row_factory = sqlite3.Row
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'runs', 'raw_records'} <= tables:
        return

    run_by_id = {r['id']: r for r in conn.execute('SELECT * FROM runs')}
    parent_by_run: dict[str, str] = {}
    if 'run_edges' in tables:
        for p, c in conn.execute('SELECT parent_run_id, child_run_id FROM run_edges'):
            if p in run_by_id:
                parent_by_run[c] = run_by_id[p]['vendor_run_id'] or p

    for rid, run in run_by_id.items():
        cwd = run['cwd']
        if is_excluded_path(cwd):
            continue
        provider = (run['provider'] or '').lower()
        host = run['host_id'] or default_host
        vendor = run['vendor_run_id'] or rid
        parent_nid = parent_by_run.get(rid)
        stream_key = run['stream_key'] or ''

        if provider == 'claude':
            agent_id = None
            if stream_key.startswith('agent:'):
                agent_id = stream_key[6:]
            elif '/agent-' in str(vendor):
                agent_id = str(vendor).split('/agent-', 1)[1]
            b = parse_claude_records(
                _iter_raw_json(conn, rid),
                host=host, source_origin='legacy-vault', source_ref=f'{source_ref}#{rid}',
                default_native_id=str(vendor).split('/', 1)[0] if '/' in str(vendor) else str(vendor),
                agent_id=agent_id, parent_native_id=parent_nid,
            )
            if b:
                if not b.cwd and cwd:
                    b.cwd = cwd
                if not b.title and run['title']:
                    b.title = run['title']
                yield b

        elif provider == 'codex':
            b = parse_codex_records(
                _iter_raw_json(conn, rid),
                host=host, source_origin='legacy-vault', source_ref=f'{source_ref}#{rid}',
                default_native_id=str(vendor),
                thread_meta={'cwd': cwd, 'title': run['title'], 'model': run['model'], 'parent_thread_id': parent_nid},
            )
            if b:
                yield b

        elif provider == 'opencode':
            b = _parse_vault_opencode_run(conn, run, parent_nid, host, source_ref)
            if b:
                yield b

        elif provider == 'antigravity':
            b = _parse_vault_antigravity_run(conn, run, parent_nid, host, source_ref)
            if b:
                yield b

        elif provider == 'cursor':
            # Cursor JSONL transcripts: simple user/assistant message objects
            turns: list[TurnRecord] = []
            seq = 0
            for rec_idx, obj in _iter_raw_json(conn, rid):
                role = str(obj.get('role') or obj.get('type') or 'unknown')
                txt = obj.get('text') or obj.get('content') or ''
                if isinstance(txt, list):
                    txt = '\n'.join(x.get('text', '') for x in txt if isinstance(x, dict) and x.get('text'))
                if not isinstance(txt, str) or not txt:
                    continue
                seq += 1
                okind, odetail = classify_user_text(txt) if role == 'user' else ('agent' if role == 'assistant' else 'unknown', f'cursor-{role}')
                turns.append(TurnRecord(
                    seq=seq, role=role, origin_kind=okind, origin_detail=odetail,
                    source_line=rec_idx, text_preview=txt[:300],
                    blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
                ))
            if turns:
                s_iso, s_ms = parse_timestamp(run['started_at'])
                yield SessionBundle(
                    harness='cursor', host=host, native_id=str(vendor),
                    source_origin='legacy-vault', source_ref=f'{source_ref}#{rid}',
                    cwd=cwd, title=run['title'], started_at=s_iso, started_ms=s_ms, turns=turns,
                )
