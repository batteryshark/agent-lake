"""Parser for raw Codex rollout JSONL / JSONL.zst files (and legacy vault Codex records)."""
from __future__ import annotations

import json
import shutil
import subprocess
import re
from pathlib import Path
from typing import Any, Iterable

from lake.policy import classify_user_text, is_excluded_path, strip_opaque
from lake.parsers.common import (
    BlockRecord,
    SessionBundle,
    ToolCallRecord,
    TurnRecord,
    int_or_none,
    make_session_key,
    parse_timestamp,
    safe_json,
)

CALL_TYPES = frozenset({
    'function_call', 'custom_tool_call', 'mcp_call', 'computer_call',
    'image_generation_call', 'web_search_call', 'tool_search_call', 'local_shell_call',
})
RESULT_TYPES = frozenset({
    'function_call_output', 'custom_tool_call_output', 'mcp_call_output',
    'computer_call_output', 'tool_search_output',
})


def _unzstd(data: bytes) -> bytes:
    try:
        from compression import zstd  # Python 3.14+
    except ImportError:
        if not shutil.which('zstd'):
            raise RuntimeError('reading .zst transcripts needs Python 3.14 or the zstd command') from None
        return subprocess.run(['zstd', '-dcq'], input=data, stdout=subprocess.PIPE, check=True).stdout
    return zstd.decompress(data)


def _extract_codex_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                for k in ('text', 'input_text', 'output_text', 'message'):
                    if isinstance(item.get(k), str) and item[k]:
                        out.append(item[k])
                        break
        return '\n'.join(out)
    if isinstance(content, dict):
        for k in ('text', 'message', 'output'):
            if isinstance(content.get(k), str):
                return content[k]
    return ''


def _extract_summary_text(summary: Any) -> str:
    if isinstance(summary, str):
        return summary
    if isinstance(summary, list):
        parts = []
        for item in summary:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get('text'), str):
                parts.append(item['text'])
        return '\n\n'.join(p for p in parts if p)
    return ''


def parse_codex_records(
    records: Iterable[tuple[int, dict[str, Any]]],
    *,
    host: str,
    source_origin: str,
    source_ref: str,
    default_native_id: str | None = None,
    thread_meta: dict[str, Any] | None = None,
) -> SessionBundle | None:
    native_id = default_native_id
    parent_native_id = None
    fork_from_native_id = None
    agent_id = None
    agent_role = None
    cwd = None
    title = None
    model = None
    meta: dict[str, Any] = {}

    if isinstance(thread_meta, dict):
        cwd = thread_meta.get('cwd') or cwd
        title = thread_meta.get('title') or thread_meta.get('name') or title
        model = thread_meta.get('model') or model
        if thread_meta.get('parent_thread_id'):
            parent_native_id = str(thread_meta['parent_thread_id'])

    turns: list[TurnRecord] = []
    tool_by_call_id: dict[str, ToolCallRecord] = {}
    tool_calls: list[ToolCallRecord] = []
    issues: list[tuple[int | None, str, str]] = []
    seq = 0

    # Track cumulative vs per-turn token counts so we never double-count.
    # Codex emits `token_usage_record` (per-API-call usage) AND `event_msg/token_count`
    # (which carries `info.last_token_usage` per turn + `info.total_token_usage` cumulative).
    saw_token_usage_records = False
    last_total_tokens: dict[str, int] = {}
    pending_tokens: dict[str, int] = {}

    def flush_pending_tokens() -> tuple[int | None, int | None, int | None, int | None]:
        if not pending_tokens:
            return None, None, None, None
        vals = (
            pending_tokens.get('input'),
            pending_tokens.get('output'),
            pending_tokens.get('cached'),
            pending_tokens.get('reasoning'),
        )
        pending_tokens.clear()
        return vals

    def add_pending_tokens(in_t: int | None, out_t: int | None, cr_t: int | None, r_t: int | None):
        if in_t:
            pending_tokens['input'] = pending_tokens.get('input', 0) + in_t
        if out_t:
            pending_tokens['output'] = pending_tokens.get('output', 0) + out_t
        if cr_t:
            pending_tokens['cached'] = pending_tokens.get('cached', 0) + cr_t
        if r_t:
            pending_tokens['reasoning'] = pending_tokens.get('reasoning', 0) + r_t

    for line_no, row in records:
        if not isinstance(row, dict):
            issues.append((line_no, 'non-object', 'expected JSON dict'))
            continue

        if 'payload' in row and isinstance(row.get('payload'), dict):
            origin = str(row.get('type') or '')
            body = row['payload']
        elif line_no == 1 and 'id' in row and 'type' not in row:
            origin = 'session_meta'
            body = row
        elif 'record_type' in row:
            origin = 'legacy_state'
            body = row
        else:
            origin = str(row.get('type') or 'response_item')
            body = row

        ts_iso, ts_ms = parse_timestamp(row.get('timestamp') or body.get('timestamp'))
        tag = body.get('type')

        if origin == 'session_meta':
            if not native_id and isinstance(body.get('id'), str):
                native_id = body['id']
            if not cwd and isinstance(body.get('cwd'), str) and body['cwd']:
                cwd = body['cwd']
            if isinstance(body.get('forked_from_id'), str) and body['forked_from_id']:
                fork_from_native_id = body['forked_from_id']
            if isinstance(body.get('parent_thread_id'), str) and body['parent_thread_id']:
                parent_native_id = body['parent_thread_id']
            src = body.get('source')
            if isinstance(src, dict) and isinstance(src.get('subagent'), dict):
                spawn = src['subagent'].get('thread_spawn')
                if isinstance(spawn, dict):
                    if spawn.get('parent_thread_id'):
                        parent_native_id = str(spawn['parent_thread_id'])
                    if spawn.get('agent_nickname'):
                        agent_id = str(spawn['agent_nickname'])
                    if spawn.get('agent_role'):
                        agent_role = str(spawn['agent_role'])
            if isinstance(body.get('agent_nickname'), str):
                agent_id = agent_id or body['agent_nickname']
            if isinstance(body.get('agent_role'), str):
                agent_role = agent_role or body['agent_role']
            if isinstance(body.get('cli_version'), str):
                meta['cli_version'] = body['cli_version']
            continue

        if origin in ('turn_context', 'world_state', 'legacy_state'):
            state = body.get('state', body) if origin == 'world_state' and isinstance(body.get('state'), dict) else body
            if not cwd and isinstance(state.get('cwd'), str) and state['cwd']:
                cwd = state['cwd']
            if isinstance(state.get('model'), str) and state['model']:
                model = state['model']
            continue

        if origin == 'token_usage_record':
            saw_token_usage_records = True
            u = body.get('usage') if isinstance(body.get('usage'), dict) else body
            if isinstance(body.get('model'), str) and body['model']:
                model = body['model']
            in_t = int_or_none(u.get('input_tokens'))
            out_t = int_or_none(u.get('output_tokens'))
            cr_t = int_or_none(u.get('cached_input_tokens'))
            if cr_t is None and isinstance(u.get('input_tokens_details'), dict):
                cr_t = int_or_none(u['input_tokens_details'].get('cached_tokens'))
            r_t = int_or_none(u.get('reasoning_output_tokens'))
            if r_t is None and isinstance(u.get('output_tokens_details'), dict):
                r_t = int_or_none(u['output_tokens_details'].get('reasoning_tokens'))
            # Attach directly to the most recent assistant turn if available, else buffer for next
            if turns and turns[-1].role == 'assistant' and turns[-1].input_tokens is None:
                turns[-1].input_tokens = in_t
                turns[-1].output_tokens = out_t
                turns[-1].cache_read_tokens = cr_t
                turns[-1].reasoning_tokens = r_t
            else:
                add_pending_tokens(in_t, out_t, cr_t, r_t)
            continue

        if origin == 'compacted' or (origin == 'response_item' and tag == 'compaction'):
            txt = body.get('message') or body.get('summary') or ''
            seq += 1
            turns.append(TurnRecord(
                seq=seq, role='compaction', origin_kind='automation', origin_detail='codex-compaction',
                timestamp=ts_iso, timestamp_ms=ts_ms, source_line=line_no,
                blocks=[BlockRecord(ordinal=0, kind='compaction', text=str(txt) if txt else None)],
            ))
            continue

        if origin == 'response_item':
            if tag in ('message', 'agent_message'):
                role = str(body.get('role') or ('assistant' if tag == 'agent_message' else 'unknown'))
                txt = _extract_codex_text(body.get('content'))
                if not txt:
                    continue
                sender_id = body.get('sender_thread_id') or body.get('author')
                sender_key = make_session_key('codex', host, str(sender_id)) if sender_id else None
                if tag == 'agent_message' or sender_key:
                    okind, odetail = 'relay', 'codex-agent-message'
                elif role == 'user':
                    okind, odetail = classify_user_text(txt)
                elif role == 'assistant':
                    okind, odetail = 'agent', 'codex-assistant'
                elif role in ('developer', 'system'):
                    okind, odetail = 'automation', f'codex-{role}'
                else:
                    okind, odetail = 'unknown', f'codex-{role}'
                in_t, out_t, cr_t, r_t = flush_pending_tokens() if role == 'assistant' else (None, None, None, None)
                seq += 1
                turns.append(TurnRecord(
                    seq=seq, role=role, origin_kind=okind, origin_detail=odetail,
                    native_item_id=str(body.get('id') or f'line:{line_no}'),
                    timestamp=ts_iso, timestamp_ms=ts_ms,
                    sender_session_key=sender_key,
                    model=model if role == 'assistant' else None,
                    input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, reasoning_tokens=r_t,
                    text_preview=txt[:300], source_line=line_no,
                    blocks=[BlockRecord(ordinal=0, kind='text', text=txt)],
                ))
                continue

            if tag == 'reasoning':
                summary_txt = _extract_summary_text(body.get('summary'))
                raw_txt = _extract_codex_text(body.get('content'))
                seq += 1
                if raw_txt:
                    blk = BlockRecord(ordinal=0, kind='thinking', text=raw_txt, thinking_kind='full')
                elif summary_txt:
                    blk = BlockRecord(ordinal=0, kind='thinking_summary', text=summary_txt, thinking_kind='summary')
                else:
                    blk = BlockRecord(ordinal=0, kind='thinking_redacted', text=None, thinking_kind='encrypted_only')
                turns.append(TurnRecord(
                    seq=seq, role='assistant', origin_kind='agent', origin_detail='codex-reasoning',
                    native_item_id=str(body.get('id') or f'line:{line_no}'),
                    timestamp=ts_iso, timestamp_ms=ts_ms,
                    model=model, source_line=line_no,
                    blocks=[blk],
                ))
                continue

            if tag in CALL_TYPES:
                cid = str(body.get('call_id') or body.get('id') or f'line:{line_no}')
                tname = str(body.get('name') or tag)
                raw_args = body.get('arguments') if 'arguments' in body else (body.get('input') if 'input' in body else body.get('action'))
                if isinstance(raw_args, str):
                    try:
                        parsed_args = strip_opaque(json.loads(raw_args))
                        args_s = safe_json(parsed_args)
                    except ValueError:
                        args_s = raw_args
                else:
                    args_s = safe_json(strip_opaque(raw_args))
                in_t, out_t, cr_t, r_t = flush_pending_tokens()
                seq += 1
                blocks = [BlockRecord(ordinal=0, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s)]
                tc = ToolCallRecord(
                    call_id=cid, tool_name=tname, request_seq=seq, started_ms=ts_ms,
                    arguments_json=args_s, status=str(body.get('status') or 'pending'),
                )
                # Inline result on mcp_call / web_search_call if already present
                if body.get('output') is not None or body.get('result') is not None or body.get('error'):
                    out_val = body.get('output') if body.get('output') is not None else body.get('result')
                    out_s = out_val if isinstance(out_val, str) else safe_json(strip_opaque(out_val))
                    err_val = body.get('error')
                    is_err = 1 if err_val else 0
                    tc.response_seq = seq
                    tc.completed_ms = ts_ms
                    tc.output_text = out_s
                    tc.is_error = is_err
                    tc.status = 'error' if is_err else 'completed'
                    if err_val:
                        tc.error_text = err_val.get('message') if isinstance(err_val, dict) else str(err_val)
                    blocks.append(BlockRecord(ordinal=1, kind='tool_result', text=out_s, call_id=cid, tool_name=tname))
                tool_calls.append(tc)
                tool_by_call_id[cid] = tc
                turns.append(TurnRecord(
                    seq=seq, role='assistant', origin_kind='agent', origin_detail=f'codex-{tag}',
                    native_item_id=cid, timestamp=ts_iso, timestamp_ms=ts_ms,
                    model=model, input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, reasoning_tokens=r_t,
                    source_line=line_no, blocks=blocks,
                ))
                continue

            if tag in RESULT_TYPES:
                cid = str(body.get('call_id') or body.get('id') or '')
                out_val = body.get('output')
                out_s = out_val if isinstance(out_val, str) else safe_json(strip_opaque(out_val))
                exit_code = None
                is_err = 1 if body.get('error') or body.get('success') is False else 0
                if isinstance(out_s, str):
                    m = re.search(r'(?i)(?:Process exited with code|Exit code:?)\s+(-?\d+)', out_s[:400])
                    if m:
                        exit_code = int_or_none(m.group(1))
                        if exit_code is not None and exit_code != 0:
                            is_err = 1
                tc = tool_by_call_id.get(cid) if cid else None
                tname = tc.tool_name if tc else str(body.get('name') or tag)
                seq += 1
                if tc is not None:
                    tc.response_seq = seq
                    tc.completed_ms = ts_ms
                    tc.output_text = out_s
                    tc.status = 'error' if is_err else 'completed'
                    tc.is_error = is_err
                    tc.exit_code = exit_code if exit_code is not None else tc.exit_code
                    if is_err and not tc.error_text:
                        tc.error_text = str(body.get('error') or (out_s[:500] if out_s else 'error'))
                else:
                    tool_calls.append(ToolCallRecord(
                        call_id=cid or None, tool_name=tname, response_seq=seq, completed_ms=ts_ms,
                        output_text=out_s, status='error' if is_err else 'completed',
                        is_error=is_err, exit_code=exit_code,
                    ))
                turns.append(TurnRecord(
                    seq=seq, role='tool', origin_kind='tool', origin_detail=f'codex-{tag}',
                    native_item_id=cid or f'line:{line_no}', timestamp=ts_iso, timestamp_ms=ts_ms,
                    source_line=line_no,
                    blocks=[BlockRecord(ordinal=0, kind='tool_result', text=out_s, call_id=cid or None, tool_name=tname)],
                ))
                continue

        if origin == 'event_msg':
            if tag == 'token_count' and not saw_token_usage_records:
                info = body.get('info')
                if isinstance(info, dict):
                    last_u = info.get('last_token_usage')
                    tot_u = info.get('total_token_usage')
                    if isinstance(last_u, dict):
                        # Only record if total_token_usage actually changed (Codex repeats token_count snapshots)
                        tot_key = {k: int_or_none(tot_u.get(k)) or 0 for k in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens')} if isinstance(tot_u, dict) else {}
                        if not tot_key or tot_key != last_total_tokens:
                            if tot_key:
                                last_total_tokens = tot_key
                            in_t = int_or_none(last_u.get('input_tokens'))
                            out_t = int_or_none(last_u.get('output_tokens'))
                            cr_t = int_or_none(last_u.get('cached_input_tokens'))
                            r_t = int_or_none(last_u.get('reasoning_output_tokens'))
                            if turns and turns[-1].role == 'assistant' and turns[-1].input_tokens is None:
                                turns[-1].input_tokens = in_t
                                turns[-1].output_tokens = out_t
                                turns[-1].cache_read_tokens = cr_t
                                turns[-1].reasoning_tokens = r_t
                            else:
                                add_pending_tokens(in_t, out_t, cr_t, r_t)
                continue

            if tag == 'thread_name_updated' and isinstance(body.get('thread_name'), str):
                title = body['thread_name']
                continue

            if tag == 'agent_reasoning':
                txt = body.get('text') or ''
                if txt:
                    seq += 1
                    turns.append(TurnRecord(
                        seq=seq, role='assistant', origin_kind='agent', origin_detail='codex-agent-reasoning',
                        timestamp=ts_iso, timestamp_ms=ts_ms, model=model, source_line=line_no,
                        blocks=[BlockRecord(ordinal=0, kind='thinking', text=str(txt), thinking_kind='full')],
                    ))
                continue

            if tag in ('error', 'stream_error', 'turn_aborted'):
                msg_txt = body.get('message') or body.get('reason') or tag
                seq += 1
                turns.append(TurnRecord(
                    seq=seq, role='error', origin_kind='automation', origin_detail=f'codex-{tag}',
                    timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=int_or_none(body.get('duration_ms')),
                    source_line=line_no,
                    blocks=[BlockRecord(ordinal=0, kind='error', text=str(msg_txt))],
                ))
                continue

            if tag == 'item_completed' and isinstance(body.get('item'), dict):
                item = body['item']
                itype = item.get('type')
                if itype == 'Reasoning':
                    st = item.get('summary_text')
                    stxt = _extract_summary_text(st) if st else ''
                    # Only emit if we don't already have an identical summary right before this
                    if stxt and not (turns and turns[-1].blocks and turns[-1].blocks[0].text == stxt):
                        seq += 1
                        turns.append(TurnRecord(
                            seq=seq, role='assistant', origin_kind='agent', origin_detail='codex-item-reasoning',
                            native_item_id=str(item.get('id') or f'line:{line_no}'),
                            timestamp=ts_iso, timestamp_ms=ts_ms, model=model, source_line=line_no,
                            blocks=[BlockRecord(ordinal=0, kind='thinking_summary', text=stxt, thinking_kind='summary')],
                        ))
                elif itype == 'CommandExecution':
                    # Enrich matching response_item tool_call with exit_code if already seen
                    cid = str(item.get('id') or '')
                    ec = int_or_none(item.get('exit_code'))
                    tc = tool_by_call_id.get(cid) if cid else None
                    if tc is not None:
                        if ec is not None:
                            tc.exit_code = ec
                            if ec != 0:
                                tc.is_error = 1
                                tc.status = 'error'
                        if item.get('status') == 'failed':
                            tc.is_error = 1
                            tc.status = 'error'
                elif itype == 'CollabAgentToolCall':
                    # Link spawned child thread if present
                    cid = str(item.get('id') or '')
                    tc = tool_by_call_id.get(cid) if cid else None
                    rids = item.get('receiver_thread_ids') or ([item['receiver_thread_id']] if item.get('receiver_thread_id') else [])
                    if tc is not None and rids:
                        tc.spawned_session_key = make_session_key('codex', host, str(rids[0]))
                continue

    if not turns and not native_id:
        return None
    if is_excluded_path(cwd):
        return None

    # Flush any trailing buffered tokens onto the last assistant turn
    if pending_tokens:
        for t in reversed(turns):
            if t.role == 'assistant':
                in_t, out_t, cr_t, r_t = flush_pending_tokens()
                t.input_tokens = (t.input_tokens or 0) + (in_t or 0) if (t.input_tokens is not None or in_t is not None) else None
                t.output_tokens = (t.output_tokens or 0) + (out_t or 0) if (t.output_tokens is not None or out_t is not None) else None
                t.cache_read_tokens = (t.cache_read_tokens or 0) + (cr_t or 0) if (t.cache_read_tokens is not None or cr_t is not None) else None
                t.reasoning_tokens = (t.reasoning_tokens or 0) + (r_t or 0) if (t.reasoning_tokens is not None or r_t is not None) else None
                break

    final_nid = native_id or Path(source_ref).stem
    bundle = SessionBundle(
        harness='codex',
        host=host,
        native_id=final_nid,
        source_origin=source_origin,
        source_ref=source_ref,
        agent_id=agent_id,
        agent_role=agent_role,
        parent_native_id=parent_native_id,
        fork_from_native_id=fork_from_native_id,
        cwd=cwd,
        title=title,
        model=model,
        meta=meta,
        turns=turns,
        tool_calls=tool_calls,
        issues=issues,
    )
    for tc in tool_calls:
        if tc.spawned_session_key:
            bundle.links.append((bundle.session_key, tc.spawned_session_key, 'spawn', tc.call_id))
    return bundle


def parse_codex_file_bytes(
    raw_bytes: bytes,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
    thread_meta: dict[str, Any] | None = None,
) -> SessionBundle | None:
    if source_ref.endswith('.zst'):
        try:
            raw_bytes = _unzstd(raw_bytes)
        except Exception:
            return None
    m = re.search(r'([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})', Path(source_ref).name, re.I)
    default_nid = m.group(1) if m else Path(source_ref).stem

    def gen():
        for i, line in enumerate(raw_bytes.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except ValueError:
                continue

    return parse_codex_records(
        gen(),
        host=host,
        source_origin=source_origin,
        source_ref=source_ref,
        default_native_id=default_nid,
        thread_meta=thread_meta,
    )
