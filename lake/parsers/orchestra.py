"""Parsers for Orchestra JSONL logs, orchestra-next.db, chief-agent .json.gz exports, and Cursor JSONL."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from lake.policy import classify_user_text, is_excluded_path, strip_opaque
from lake.parsers.claude import parse_claude_jsonl_bytes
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


def parse_orchestra_jsonl_bytes(
    raw_bytes: bytes,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
    cwd: str | None = None,
) -> SessionBundle | None:
    p = Path(source_ref)
    # Derive project cwd from path like /my-project/.orchestra/logs/run-37.jsonl
    if not cwd and '.orchestra' in p.parts:
        idx = p.parts.index('.orchestra')
        if idx > 0:
            cwd = str(Path(*p.parts[:idx]))
    if is_excluded_path(cwd):
        return None
    proj = Path(cwd).name if cwd else 'orchestra'
    native_id = f'{proj}:{p.stem}'

    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    tool_by_cid: dict[str, ToolCallRecord] = {}
    seq = 0

    for i, line in enumerate(raw_bytes.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        etype = str(obj.get('type') or '')
        if etype in ('assistant/chunk', 'stream_event', 'request/header', 'request/context'):
            continue
        ts_iso, ts_ms = parse_timestamp(obj.get('timestamp') or obj.get('time'))
        part = obj.get('part') if isinstance(obj.get('part'), dict) else obj

        if etype in ('text', 'assistant/message') and isinstance(part.get('text'), str) and part['text']:
            seq += 1
            turns.append(TurnRecord(
                seq=seq, role='assistant', origin_kind='agent', origin_detail=f'orchestra-{etype}',
                timestamp=ts_iso, timestamp_ms=ts_ms, text_preview=part['text'][:300], source_line=i,
                blocks=[BlockRecord(ordinal=0, kind='text', text=part['text'])],
            ))
        elif etype == 'reasoning' and isinstance(part.get('text'), str):
            seq += 1
            turns.append(TurnRecord(
                seq=seq, role='assistant', origin_kind='agent', origin_detail='orchestra-reasoning',
                timestamp=ts_iso, timestamp_ms=ts_ms, source_line=i,
                blocks=[BlockRecord(ordinal=0, kind='thinking' if part['text'] else 'thinking_redacted', text=part['text'] or None, thinking_kind='full' if part['text'] else 'encrypted_only')],
            ))
        elif etype in ('tool_use', 'tool/call'):
            tname = str(part.get('tool') or part.get('name') or 'unknown')
            cid = str(part.get('callID') or part.get('id') or f'o:{i}')
            st = part.get('state') if isinstance(part.get('state'), dict) else part
            args_s = safe_json(strip_opaque(st.get('input') if 'input' in st else st.get('arguments')))
            out_txt = st.get('output') if isinstance(st.get('output'), str) else None
            status = str(st.get('status') or ('completed' if out_txt is not None else 'pending'))
            is_err = 1 if status == 'error' else 0
            seq += 1
            blocks = [BlockRecord(ordinal=0, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s)]
            if out_txt is not None:
                blocks.append(BlockRecord(ordinal=1, kind='tool_result', text=out_txt, call_id=cid, tool_name=tname))
            tc = ToolCallRecord(
                call_id=cid, tool_name=tname, request_seq=seq,
                response_seq=(seq if out_txt is not None else None),
                started_ms=ts_ms, arguments_json=args_s, output_text=out_txt, status=status, is_error=is_err,
            )
            tool_calls.append(tc)
            tool_by_cid[cid] = tc
            turns.append(TurnRecord(
                seq=seq, role='assistant', origin_kind='agent', origin_detail=f'orchestra-{etype}',
                native_item_id=cid, timestamp=ts_iso, timestamp_ms=ts_ms, source_line=i, blocks=blocks,
            ))
        elif etype == 'tool/result':
            cid = str(part.get('callID') or part.get('id') or '')
            out_txt = part.get('output') if isinstance(part.get('output'), str) else safe_json(strip_opaque(part.get('result')))
            is_err = 1 if part.get('is_error') or part.get('error') else 0
            tc = tool_by_cid.get(cid)
            seq += 1
            if tc:
                tc.response_seq = seq
                tc.completed_ms = ts_ms
                tc.output_text = out_txt
                tc.is_error = is_err
                tc.status = 'error' if is_err else 'completed'
            turns.append(TurnRecord(
                seq=seq, role='tool', origin_kind='tool', origin_detail='orchestra-tool-result',
                native_item_id=cid or f'r:{i}', timestamp=ts_iso, timestamp_ms=ts_ms, source_line=i,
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
    return SessionBundle(
        harness='orchestra', host=host, native_id=native_id,
        source_origin=source_origin, source_ref=source_ref,
        cwd=cwd, title=f'Orchestra {native_id}', turns=turns, tool_calls=tool_calls,
    )


def parse_chief_export_gz_bytes(
    raw_bytes: bytes,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> SessionBundle | None:
    """Parse chief-agent / OpenCode .json.gz session exports."""
    try:
        data = json.loads(gzip.decompress(raw_bytes))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    info = data.get('info') if isinstance(data.get('info'), dict) else data
    sid = str(info.get('id') or Path(source_ref).name.split('__')[0])
    cwd = info.get('directory') or info.get('cwd')
    if is_excluded_path(cwd):
        return None
    title = info.get('title')
    parent_id = info.get('parentID') or info.get('parent_id')
    s_iso, s_ms = parse_timestamp((info.get('time') or {}).get('created') if isinstance(info.get('time'), dict) else info.get('time_created'))

    msgs = data.get('messages') or []
    if not isinstance(msgs, list):
        return None

    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    seq = 0
    for idx, m in enumerate(msgs, 1):
        if not isinstance(m, dict):
            continue
        minfo = m.get('info') if isinstance(m.get('info'), dict) else m
        mparts = m.get('parts') if isinstance(m.get('parts'), list) else []
        role = str(minfo.get('role') or minfo.get('type') or 'unknown')
        ts_iso, ts_ms = parse_timestamp((minfo.get('time') or {}).get('created') if isinstance(minfo.get('time'), dict) else minfo.get('time_created'))
        tok = minfo.get('tokens') if isinstance(minfo.get('tokens'), dict) else {}
        cache = tok.get('cache') if isinstance(tok.get('cache'), dict) else {}
        in_t = int_or_none(tok.get('input'))
        out_t = int_or_none(tok.get('output'))
        reas_t = int_or_none(tok.get('reasoning'))
        cr_t = int_or_none(cache.get('read'))
        cw_t = int_or_none(cache.get('write'))
        cost_usd = float_or_none(minfo.get('cost'))
        rmod = minfo.get('modelID') or (minfo.get('model', {}).get('id') if isinstance(minfo.get('model'), dict) else None)

        blocks: list[BlockRecord] = []
        plain: list[str] = []
        seq += 1
        ord_i = 0
        if isinstance(minfo.get('text'), str) and minfo['text']:
            plain.append(minfo['text'])
            blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=minfo['text']))
            ord_i += 1
        for pr in mparts:
            if not isinstance(pr, dict):
                continue
            pt = pr.get('type')
            if pt == 'text' and pr.get('text'):
                plain.append(pr['text'])
                blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=pr['text']))
                ord_i += 1
            elif pt == 'reasoning':
                txt = pr.get('text') or ''
                blocks.append(BlockRecord(ordinal=ord_i, kind='thinking' if txt else 'thinking_redacted', text=txt or None, thinking_kind='full' if txt else 'encrypted_only'))
                ord_i += 1
            elif pt == 'tool':
                tname = str(pr.get('tool') or pr.get('name') or 'unknown')
                cid = str(pr.get('callID') or pr.get('id') or f'c:{seq}:{ord_i}')
                st = pr.get('state') if isinstance(pr.get('state'), dict) else {}
                args_s = safe_json(strip_opaque(st.get('input')))
                out_txt = st.get('output') if isinstance(st.get('output'), str) else '\n'.join(
                    x.get('text', '') for x in (st.get('content') or []) if isinstance(x, dict) and x.get('text')
                )
                status = str(st.get('status') or 'unknown')
                err_txt = str(st.get('error')) if st.get('error') else None
                is_err = 1 if (status == 'error' or err_txt) else 0
                blocks.append(BlockRecord(ordinal=ord_i, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                ord_i += 1
                if out_txt or err_txt or status in ('completed', 'error'):
                    blocks.append(BlockRecord(ordinal=ord_i, kind='tool_result', text=out_txt or err_txt, call_id=cid, tool_name=tname))
                    ord_i += 1
                tool_calls.append(ToolCallRecord(
                    call_id=cid, tool_name=tname, request_seq=seq,
                    response_seq=(seq if status in ('completed', 'error') else None),
                    started_ms=ts_ms, arguments_json=args_s, output_text=out_txt,
                    status=status, is_error=is_err, error_text=err_txt,
                ))
        if not blocks and in_t is None and out_t is None:
            seq -= 1
            continue
        joined = '\n'.join(plain)
        if role == 'user':
            okind, odetail = classify_user_text(joined)
        elif role == 'assistant':
            okind, odetail = 'agent', 'chief-export-assistant'
        else:
            okind, odetail = 'automation', f'chief-export-{role}'
        turns.append(TurnRecord(
            seq=seq, role=role, origin_kind=okind, origin_detail=odetail,
            native_item_id=str(minfo.get('id') or idx), timestamp=ts_iso, timestamp_ms=ts_ms,
            model=str(rmod) if rmod else None,
            input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
            cost_usd=cost_usd, text_preview=joined[:300] if joined else None, blocks=blocks,
        ))

    if not turns:
        return None
    return SessionBundle(
        harness='opencode', host=host, native_id=sid,
        source_origin=source_origin, source_ref=source_ref,
        parent_native_id=str(parent_id) if parent_id else None,
        cwd=cwd, title=title, started_at=s_iso, started_ms=s_ms,
        turns=turns, tool_calls=tool_calls,
    )


def _extract_text_parts(content: Any) -> str:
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


def parse_orchestra_next_db(
    conn: sqlite3.Connection,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> Iterator[SessionBundle]:
    """Parse orchestra-next.db (runs + dsh.* events)."""
    conn.row_factory = sqlite3.Row
    runs = [dict(r) for r in conn.execute('SELECT * FROM runs ORDER BY id')]
    id_to_native = {r['id']: f'orchestra-next:{r["slug"]}' for r in runs}

    for run in runs:
        cwd = run.get('cwd') or run.get('workdir')
        if is_excluded_path(cwd) or is_excluded_path(run.get('workdir')):
            continue
        rid = run['id']
        native_id = id_to_native[rid]
        parent_native = id_to_native.get(run.get('parent_run_id')) if run.get('parent_run_id') else None
        s_iso, s_ms = parse_timestamp(run.get('started_at') or run.get('created_at'))
        e_iso, e_ms = parse_timestamp(run.get('finished_at') or run.get('updated_at'))
        default_model = run.get('route_model')

        turns: list[TurnRecord] = []
        tool_calls: list[ToolCallRecord] = []
        tool_by_cid: dict[str, ToolCallRecord] = {}
        seq = 0

        rows = conn.execute(
            "SELECT id, source_seq, type, payload_json, created_at FROM events "
            "WHERE run_id=? AND type IN ('dsh.user/message','dsh.assistant/message','dsh.tool/result') "
            "ORDER BY source_seq, id",
            (rid,),
        )
        for ev in rows:
            etype = ev['type']
            ts_iso, ts_ms = parse_timestamp(ev['created_at'])
            try:
                payload = json.loads(ev['payload_json']) if ev['payload_json'] else {}
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue

            if etype == 'dsh.user/message':
                txt = _extract_text_parts(payload.get('content'))
                if not txt:
                    continue
                seq += 1
                okind, odetail = classify_user_text(txt)
                turns.append(TurnRecord(
                    seq=seq, role='user', origin_kind=okind, origin_detail=f'orchestra-next-{odetail}',
                    native_item_id=str(ev['id']), timestamp=ts_iso, timestamp_ms=ts_ms,
                    text_preview=txt[:300],
                    blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
                ))

            elif etype == 'dsh.assistant/message':
                msg = payload.get('message') if isinstance(payload.get('message'), dict) else {}
                content = msg.get('content') if isinstance(msg.get('content'), list) else []
                usage = payload.get('usage') if isinstance(payload.get('usage'), dict) else {}
                src = msg.get('source') if isinstance(msg.get('source'), dict) else {}
                model = src.get('model') or default_model

                blocks: list[BlockRecord] = []
                plain: list[str] = []
                seq += 1
                ord_i = 0
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    it = item.get('type')
                    if it == 'reasoning':
                        rtxt = item.get('text') or ''
                        blocks.append(BlockRecord(
                            ordinal=ord_i,
                            kind='thinking' if rtxt else 'thinking_redacted',
                            text=rtxt or None,
                            thinking_kind='full' if rtxt else 'encrypted_only',
                        ))
                        ord_i += 1
                    elif it == 'text' and isinstance(item.get('text'), str) and item['text']:
                        plain.append(item['text'])
                        blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=item['text']))
                        ord_i += 1
                    elif it in ('tool-call', 'tool_call', 'tool_use'):
                        tname = str(item.get('name') or 'unknown')
                        cid = str(item.get('id') or f'on:{ev["id"]}:{ord_i}')
                        raw_args = item.get('arguments') if 'arguments' in item else item.get('input')
                        if isinstance(raw_args, str):
                            try:
                                raw_args = json.loads(raw_args)
                            except ValueError:
                                pass
                        args_s = safe_json(strip_opaque(raw_args))
                        blocks.append(BlockRecord(ordinal=ord_i, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                        ord_i += 1
                        tc = ToolCallRecord(
                            call_id=cid, tool_name=tname, request_seq=seq,
                            started_ms=ts_ms, arguments_json=args_s,
                        )
                        tool_calls.append(tc)
                        tool_by_cid[cid] = tc

                if not blocks and not usage:
                    seq -= 1
                    continue
                joined = '\n'.join(plain)
                turns.append(TurnRecord(
                    seq=seq, role='assistant', origin_kind='agent', origin_detail='orchestra-next-assistant',
                    native_item_id=str(msg.get('id') or ev['id']), timestamp=ts_iso, timestamp_ms=ts_ms,
                    model=str(model) if model else None,
                    input_tokens=int_or_none(usage.get('inputTokens')),
                    output_tokens=int_or_none(usage.get('outputTokens')),
                    cache_read_tokens=int_or_none(usage.get('cacheReadTokens')),
                    cache_write_tokens=int_or_none(usage.get('cacheWriteTokens')),
                    reasoning_tokens=int_or_none(usage.get('reasoningTokens')),
                    text_preview=joined[:300] if joined else None,
                    blocks=blocks,
                ))

            elif etype == 'dsh.tool/result':
                msg = payload.get('message') if isinstance(payload.get('message'), dict) else {}
                content = msg.get('content') if isinstance(msg.get('content'), list) else []
                blocks = []
                seq += 1
                ord_i = 0
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get('toolCallId') or (msg.get('source') or {}).get('callId') or '')
                    out_txt = _extract_text_parts(item.get('content'))
                    is_err = 1 if (item.get('isError') or item.get('error')) else 0
                    tc = tool_by_cid.get(cid)
                    if tc:
                        tc.response_seq = seq
                        tc.completed_ms = ts_ms
                        tc.output_text = out_txt
                        tc.is_error = is_err
                        tc.status = 'error' if is_err else 'completed'
                        if is_err:
                            tc.error_text = out_txt[:500] if out_txt else 'error'
                    blocks.append(BlockRecord(
                        ordinal=ord_i, kind='tool_result', text=out_txt or None,
                        call_id=cid or None, tool_name=tc.tool_name if tc else 'unknown',
                    ))
                    ord_i += 1
                if not blocks:
                    seq -= 1
                    continue
                turns.append(TurnRecord(
                    seq=seq, role='tool', origin_kind='tool', origin_detail='orchestra-next-tool-result',
                    native_item_id=str(ev['id']), timestamp=ts_iso, timestamp_ms=ts_ms, blocks=blocks,
                ))

        if not turns:
            continue
        meta = {
            k: run.get(k)
            for k in ('slug', 'group_id', 'branch', 'strategy', 'status', 'route_provider', 'route_effort', 'requested_by', 'summary', 'error', 'objective')
            if run.get(k) is not None
        }
        yield SessionBundle(
            harness='orchestra', host=host, native_id=native_id,
            source_origin=source_origin, source_ref=f'{source_ref}#run:{rid}',
            parent_native_id=parent_native,
            cwd=cwd,
            title=run.get('title') or f'Orchestra-next {run["slug"]}',
            model=str(default_model) if default_model else None,
            started_at=s_iso, started_ms=s_ms, ended_at=e_iso, ended_ms=e_ms,
            meta=meta, turns=turns, tool_calls=tool_calls,
        )


def parse_cursor_jsonl_bytes(
    raw_bytes: bytes,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
) -> SessionBundle | None:
    """Parse Cursor agent-transcripts JSONL (or Claude-compatible Cursor JSONL)."""
    if is_excluded_path(source_ref):
        return None
    lines = [ln.strip() for ln in raw_bytes.splitlines() if ln.strip()]
    if not lines:
        return None
    first = None
    for ln in lines[:5]:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                first = obj
                break
        except ValueError:
            continue
    if first is None:
        return None

    # Claude-Code-compatible JSONL stored inside Cursor's projects tree
    if 'parentUuid' in first or 'sessionId' in first or first.get('type') in ('queue-operation', 'user', 'assistant', 'system'):
        sb = parse_claude_jsonl_bytes(
            raw_bytes, host=host, source_origin=source_origin, source_ref=source_ref,
        )
        if sb is not None:
            sb.harness = 'cursor'
        return sb

    # Native Cursor agent-transcripts JSONL: {"role": "user"|"assistant", "message": {"content": [...]}}
    p = Path(source_ref)
    native_id = p.stem
    cwd = None
    if 'projects' in p.parts:
        pidx = p.parts.index('projects')
        if pidx + 1 < len(p.parts):
            proj_slug = p.parts[pidx + 1]
            if proj_slug.startswith('Users-'):
                cwd = '/' + proj_slug.replace('-', '/', 3)
            elif proj_slug.startswith('-Users-'):
                cwd = '/' + proj_slug.lstrip('-').replace('-', '/', 3)
            elif proj_slug.lower().startswith(('c-users-', 'g-')):
                cwd = proj_slug
    if is_excluded_path(cwd):
        return None

    turns: list[TurnRecord] = []
    tool_calls: list[ToolCallRecord] = []
    tool_by_cid: dict[str, ToolCallRecord] = {}
    seq = 0

    for i, ln in enumerate(lines, 1):
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        role = str(obj.get('role') or 'unknown')
        msg = obj.get('message') if isinstance(obj.get('message'), dict) else {}
        content = msg.get('content')
        ts_iso, ts_ms = parse_timestamp(obj.get('timestamp'))

        blocks: list[BlockRecord] = []
        plain: list[str] = []
        seq += 1
        ord_i = 0

        if isinstance(content, str) and content:
            plain.append(content)
            blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=content))
            ord_i += 1
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str) and item:
                    plain.append(item)
                    blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=item))
                    ord_i += 1
                elif isinstance(item, dict):
                    it = item.get('type')
                    if it == 'text' and isinstance(item.get('text'), str) and item['text']:
                        plain.append(item['text'])
                        blocks.append(BlockRecord(ordinal=ord_i, kind='text', text=item['text']))
                        ord_i += 1
                    elif it in ('thinking', 'reasoning'):
                        t = item.get('thinking') or item.get('text') or ''
                        blocks.append(BlockRecord(
                            ordinal=ord_i,
                            kind='thinking' if t else 'thinking_redacted',
                            text=t or None,
                            thinking_kind='full' if t else 'encrypted_only',
                        ))
                        ord_i += 1
                    elif it in ('tool_use', 'tool-call'):
                        tname = str(item.get('name') or 'unknown')
                        cid = str(item.get('id') or f'cur:{i}:{ord_i}')
                        args_s = safe_json(strip_opaque(item.get('input') if 'input' in item else item.get('arguments')))
                        blocks.append(BlockRecord(ordinal=ord_i, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s))
                        ord_i += 1
                        tc = ToolCallRecord(
                            call_id=cid, tool_name=tname, request_seq=seq,
                            started_ms=ts_ms, arguments_json=args_s,
                        )
                        tool_calls.append(tc)
                        tool_by_cid[cid] = tc
                    elif it in ('tool_result', 'tool-result'):
                        cid = str(item.get('tool_use_id') or item.get('toolCallId') or '')
                        out_txt = _extract_text_parts(item.get('content'))
                        is_err = 1 if item.get('is_error') else 0
                        tc = tool_by_cid.get(cid)
                        if tc:
                            tc.response_seq = seq
                            tc.completed_ms = ts_ms
                            tc.output_text = out_txt
                            tc.is_error = is_err
                            tc.status = 'error' if is_err else 'completed'
                        blocks.append(BlockRecord(
                            ordinal=ord_i, kind='tool_result', text=out_txt or None,
                            call_id=cid or None, tool_name=tc.tool_name if tc else 'unknown',
                        ))
                        ord_i += 1

        if not blocks:
            seq -= 1
            continue
        joined = '\n'.join(plain)
        if role == 'user':
            clean_for_cls = joined.replace('<user_query>', '').replace('</user_query>', '').strip()
            okind, odetail = classify_user_text(clean_for_cls)
        elif role == 'assistant':
            okind, odetail = 'agent', 'cursor-assistant'
        else:
            okind, odetail = 'automation', f'cursor-{role}'
        turns.append(TurnRecord(
            seq=seq, role=role, origin_kind=okind, origin_detail=odetail,
            timestamp=ts_iso, timestamp_ms=ts_ms, source_line=i,
            text_preview=joined[:300] if joined else None, blocks=blocks,
        ))

    if not turns:
        return None
    return SessionBundle(
        harness='cursor', host=host, native_id=native_id,
        source_origin=source_origin, source_ref=source_ref,
        cwd=cwd, turns=turns, tool_calls=tool_calls,
    )
