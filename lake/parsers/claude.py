"""Parser for raw Claude Code JSONL transcripts (CLI, Desktop, subagents, workflows, and legacy vault records)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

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

# Skip pure wire-level/bookkeeping record types that hold no dialogue, tool, or usage info.
SKIP_TYPES = frozenset({
    'api-request', 'api-request-blob', 'api-request-shape', 'api-request-route',
    'file-history-snapshot', 'file-history-delta', 'last-prompt', 'cost-state',
    'bridge-session', 'tools-used', 'atis-latch', 'denial-counts',
    'data-flow-records', 'data-flow-incomplete', 'artifact-autoreact-ledger',
    'session-owner', 'progress',
})


def _extract_claude_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get('text'), str):
                parts.append(item['text'])
        return '\n'.join(parts)
    if isinstance(content, dict) and isinstance(content.get('text'), str):
        return content['text']
    return ''


def _classify_claude_user_origin(row: dict[str, Any], text: str, is_tool_result_only: bool) -> tuple[str, str, str | None]:
    if is_tool_result_only:
        return 'tool', 'tool-result', None
    if row.get('isMeta'):
        return 'automation', 'claude-isMeta', None
    turn_origin = row.get('turnOrigin')
    origin = row.get('origin')
    origin_kind = origin.get('kind') if isinstance(origin, dict) else (origin if isinstance(origin, str) else None)
    if turn_origin == 'task-notification' or origin_kind == 'task-notification' or row.get('commandMode') == 'task-notification':
        return 'automation', 'claude-task-notification', None
    if origin_kind == 'peer' or (isinstance(origin, dict) and (origin.get('fromSession') or origin.get('senderTaskId'))):
        sender = origin.get('fromSession') or origin.get('senderTaskId') if isinstance(origin, dict) else None
        return 'relay', 'claude-peer-relay', str(sender) if sender else None
    if row.get('isCompactSummary'):
        return 'automation', 'claude-compaction-summary', None
    if row.get('isSidechain') and row.get('parentUuid') is None and text:
        return 'relay', 'claude-subagent-prompt', None
    if turn_origin == 'human' or origin_kind == 'human':
        return 'human', 'claude-reported-human', None
    okind, odetail = classify_user_text(text)
    return okind, odetail, None


def _extract_exit_code(tool_use_result: Any, output_text: str) -> int | None:
    if isinstance(tool_use_result, dict):
        for k in ('exitCode', 'exit_code', 'exit', 'code'):
            v = int_or_none(tool_use_result.get(k))
            if v is not None:
                return v
    if output_text:
        m = re.search(r'(?i)(?:exit code|exited with code)[:\s]+(-?\d+)', output_text[:500])
        if m:
            return int_or_none(m.group(1))
    return None


def parse_claude_records(
    records: Iterable[tuple[int, dict[str, Any]]],
    *,
    host: str,
    source_origin: str,
    source_ref: str,
    default_native_id: str | None = None,
    agent_id: str | None = None,
    parent_native_id: str | None = None,
    meta_sidecar: dict[str, Any] | None = None,
) -> SessionBundle | None:
    """Parse an iterable of (line_no, json_obj) Claude Code rows into a unified SessionBundle."""
    native_id = default_native_id
    detected_agent_id = agent_id
    detected_parent = parent_native_id
    fork_from = None
    cwd = None
    title = None
    model = None
    agent_role = None
    meta: dict[str, Any] = {}
    if isinstance(meta_sidecar, dict):
        agent_role = meta_sidecar.get('agentType') or meta_sidecar.get('subagentType')
        if meta_sidecar.get('parentAgentId'):
            meta['parentAgentId'] = meta_sidecar['parentAgentId']
        if meta_sidecar.get('description'):
            title = str(meta_sidecar['description'])[:240]

    turns: list[TurnRecord] = []
    tool_by_call_id: dict[str, ToolCallRecord] = {}
    tool_calls: list[ToolCallRecord] = []
    links: list[tuple[str, str, str, str | None]] = []
    issues: list[tuple[int | None, str, str]] = []
    seq = 0
    seen_assistant_msg_usage: set[str] = set()

    for line_no, row in records:
        if not isinstance(row, dict):
            issues.append((line_no, 'non-object', 'expected JSON dict'))
            continue

        rtype = row.get('type')
        if not cwd and isinstance(row.get('cwd'), str) and row['cwd']:
            cwd = row['cwd']
        if isinstance(row.get('relocatedCwd'), str) and row['relocatedCwd']:
            cwd = row['relocatedCwd']
        if not native_id and isinstance(row.get('sessionId'), str) and row['sessionId']:
            native_id = row['sessionId']
        if not detected_agent_id and isinstance(row.get('agentId'), str) and row['agentId']:
            detected_agent_id = row['agentId']
        if not detected_parent:
            for pk in ('parentSessionId', 'sourceSessionId'):
                if isinstance(row.get(pk), str) and row[pk] and row[pk] != native_id:
                    detected_parent = row[pk]
                    break
        if isinstance(row.get('forkedFrom'), dict) and row['forkedFrom'].get('sessionId'):
            fork_from = str(row['forkedFrom']['sessionId'])
        if rtype == 'derived-from' and isinstance(row.get('sessions'), list) and row['sessions']:
            first = row['sessions'][0]
            if isinstance(first, dict) and first.get('id'):
                fork_from = str(first['id'])
        if rtype in ('custom-title', 'ai-title', 'summary'):
            t = row.get('customTitle') or row.get('aiTitle') or row.get('summary')
            if isinstance(t, str) and t.strip():
                title = t.strip()
            continue
        if rtype == 'agent-name' and isinstance(row.get('agentName'), str):
            agent_role = agent_role or row['agentName']
            continue
        if rtype in SKIP_TYPES:
            continue

        ts_iso, ts_ms = parse_timestamp(row.get('timestamp'))
        item_id = row.get('uuid') if isinstance(row.get('uuid'), str) else f'line:{line_no}'
        parent_item = row.get('parentUuid') or row.get('logicalParentUuid')
        if not isinstance(parent_item, str):
            parent_item = None

        if rtype == 'system':
            subtype = row.get('subtype')
            is_err = (subtype == 'api_error' or row.get('level') == 'error' or 'error' in row)
            is_comp = (subtype == 'compact_boundary')
            txt = row.get('content')
            if not isinstance(txt, str):
                err_obj = row.get('error')
                txt = err_obj.get('message') if isinstance(err_obj, dict) else (str(err_obj) if err_obj else subtype or '')
            seq += 1
            bkind = 'error' if is_err else ('compaction' if is_comp else 'text')
            turns.append(TurnRecord(
                seq=seq,
                role='error' if is_err else ('compaction' if is_comp else 'system'),
                origin_kind='automation',
                origin_detail=f'claude-system:{subtype or "event"}',
                native_item_id=item_id,
                parent_item_id=parent_item,
                timestamp=ts_iso,
                timestamp_ms=ts_ms,
                duration_ms=int_or_none(row.get('durationMs')),
                source_line=line_no,
                blocks=[BlockRecord(ordinal=0, kind=bkind, text=str(txt) if txt else None)],
            ))
            continue

        if rtype == 'attachment':
            att = row.get('attachment')
            if not isinstance(att, dict):
                continue
            atype = att.get('type')
            if atype == 'queued_command' and isinstance(att.get('prompt'), str):
                seq += 1
                okind, odetail = classify_user_text(att['prompt'])
                turns.append(TurnRecord(
                    seq=seq, role='user', origin_kind=okind, origin_detail=f'claude-queued:{odetail}',
                    native_item_id=item_id, parent_item_id=parent_item,
                    timestamp=ts_iso, timestamp_ms=ts_ms, source_line=line_no,
                    blocks=[BlockRecord(ordinal=0, kind='text', text=att['prompt'])],
                ))
            continue

        if rtype not in ('user', 'assistant'):
            continue

        msg = row.get('message')
        if not isinstance(msg, dict):
            continue
        role = msg.get('role') or rtype
        raw_content = msg.get('content')
        if isinstance(raw_content, str):
            raw_blocks = [{'type': 'text', 'text': raw_content}]
        elif isinstance(raw_content, list):
            raw_blocks = raw_content
        else:
            raw_blocks = []

        # Token usage (Claude repeats the same message.id across streamed chunks; avoid double-counting)
        in_tok = out_tok = cr_tok = cw_tok = reas_tok = None
        msg_id = msg.get('id') if isinstance(msg.get('id'), str) else None
        usage = msg.get('usage')
        if isinstance(usage, dict) and (msg_id is None or msg_id not in seen_assistant_msg_usage):
            if msg_id:
                seen_assistant_msg_usage.add(msg_id)
            in_tok = int_or_none(usage.get('input_tokens'))
            out_tok = int_or_none(usage.get('output_tokens'))
            cr_tok = int_or_none(usage.get('cache_read_input_tokens'))
            cw_tok = int_or_none(usage.get('cache_creation_input_tokens'))
            out_det = usage.get('output_tokens_details')
            if isinstance(out_det, dict):
                reas_tok = int_or_none(out_det.get('thinking_tokens') or out_det.get('reasoning_tokens'))

        row_model = msg.get('model') if isinstance(msg.get('model'), str) else row.get('requestedModel')
        if isinstance(row_model, str) and row_model:
            model = row_model
        stop_reason = msg.get('stop_reason') if isinstance(msg.get('stop_reason'), str) else None
        cost_usd = float_or_none(row.get('costUSD'))
        dur_ms = int_or_none(row.get('durationMs')) or int_or_none(row.get('thinkingDurationMs'))

        blocks: list[BlockRecord] = []
        has_tool_result = False
        has_non_tool_result = False
        plain_texts: list[str] = []
        seq += 1

        for ordinal, blk in enumerate(raw_blocks):
            if isinstance(blk, str):
                blk = {'type': 'text', 'text': blk}
            if not isinstance(blk, dict):
                continue
            btype = blk.get('type')

            if btype == 'text':
                txt = blk.get('text') or ''
                if txt:
                    plain_texts.append(txt)
                    has_non_tool_result = True
                bkind = 'error' if row.get('isApiErrorMessage') else ('compaction' if row.get('isCompactSummary') else 'text')
                blocks.append(BlockRecord(ordinal=ordinal, kind=bkind, text=txt))

            elif btype in ('thinking', 'thinking_summary', 'redacted_thinking'):
                has_non_tool_result = True
                if btype == 'redacted_thinking':
                    blocks.append(BlockRecord(ordinal=ordinal, kind='thinking_redacted', text=None, thinking_kind='encrypted_only'))
                else:
                    ttext = blk.get('thinking') if btype == 'thinking' else blk.get('text')
                    if not (isinstance(ttext, str) and ttext):
                        ttext = blk.get('summary')
                    disp = row.get('thinkingDisplay')
                    if isinstance(ttext, str) and ttext:
                        if btype == 'thinking_summary' or disp == 'summarized':
                            blocks.append(BlockRecord(ordinal=ordinal, kind='thinking_summary', text=ttext, thinking_kind='summary'))
                        elif disp == 'updates':
                            blocks.append(BlockRecord(ordinal=ordinal, kind='thinking', text=ttext, thinking_kind='updates'))
                        else:
                            blocks.append(BlockRecord(ordinal=ordinal, kind='thinking', text=ttext, thinking_kind='full'))
                    else:
                        # Empty thinking block with only a cryptographic signature -> encrypted_only
                        blocks.append(BlockRecord(ordinal=ordinal, kind='thinking_redacted', text=None, thinking_kind='encrypted_only'))

            elif btype in ('tool_use', 'server_tool_use'):
                has_non_tool_result = True
                cid = str(blk.get('id')) if blk.get('id') is not None else None
                tname = str(blk.get('name') or 'unknown')
                args = strip_opaque(blk.get('input'))
                args_s = safe_json(args)
                blocks.append(BlockRecord(
                    ordinal=ordinal, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s,
                ))
                tc = ToolCallRecord(
                    call_id=cid, tool_name=tname, request_seq=seq, started_ms=ts_ms,
                    arguments_json=args_s, status='pending',
                )
                tool_calls.append(tc)
                if cid:
                    tool_by_call_id[cid] = tc

            elif isinstance(btype, str) and btype.endswith('tool_result'):
                has_tool_result = True
                cid = str(blk.get('tool_use_id')) if blk.get('tool_use_id') is not None else None
                is_err = 1 if blk.get('is_error') else 0
                out_txt = _extract_claude_text(blk.get('content'))
                tur = row.get('toolUseResult')
                if not out_txt and isinstance(tur, dict):
                    out_txt = str(tur.get('stdout') or tur.get('stderr') or tur.get('content') or '')
                exit_code = _extract_exit_code(tur, out_txt)
                spawned_key = None
                if isinstance(tur, dict) and isinstance(tur.get('agentId'), str) and tur['agentId']:
                    spawn_nid = f"{native_id}/agent-{tur['agentId']}" if native_id else f"agent-{tur['agentId']}"
                    spawned_key = make_session_key('claude', host, spawn_nid)
                tc = tool_by_call_id.get(cid) if cid else None
                tname = tc.tool_name if tc else 'unknown'
                blocks.append(BlockRecord(
                    ordinal=ordinal, kind='tool_result', text=out_txt, call_id=cid, tool_name=tname,
                ))
                if tc is not None:
                    tc.response_seq = seq
                    tc.completed_ms = ts_ms
                    tc.output_text = out_txt
                    tc.is_error = is_err
                    tc.status = 'error' if is_err else 'completed'
                    tc.exit_code = exit_code
                    if is_err:
                        tc.error_text = out_txt[:1000] if out_txt else 'tool_error'
                    if spawned_key:
                        tc.spawned_session_key = spawned_key
                else:
                    tool_calls.append(ToolCallRecord(
                        call_id=cid, tool_name=tname, response_seq=seq, completed_ms=ts_ms,
                        output_text=out_txt, status='error' if is_err else 'completed',
                        is_error=is_err, exit_code=exit_code,
                        error_text=(out_txt[:1000] if is_err and out_txt else None),
                        spawned_session_key=spawned_key,
                    ))

            elif btype in ('image', 'document'):
                has_non_tool_result = True
                src = blk.get('source') if isinstance(blk.get('source'), dict) else {}
                mime = src.get('media_type') or src.get('mime')
                data_b64 = src.get('data') if isinstance(src.get('data'), str) else ''
                blocks.append(BlockRecord(
                    ordinal=ordinal, kind='media',
                    media_mime=str(mime) if mime else None,
                    media_bytes=(len(data_b64) * 3 // 4) if data_b64 else None,
                ))

        if not blocks and in_tok is None and out_tok is None:
            seq -= 1
            continue

        joined_text = '\n'.join(plain_texts)
        sender_key = None
        if role == 'user':
            okind, odetail, sender_id = _classify_claude_user_origin(
                row, joined_text, is_tool_result_only=(has_tool_result and not has_non_tool_result)
            )
            if sender_id:
                sender_key = make_session_key('claude', host, sender_id)
        elif role == 'assistant':
            okind, odetail = 'agent', 'claude-assistant'
        else:
            okind, odetail = 'automation', f'claude-{role}'

        turns.append(TurnRecord(
            seq=seq, role=('tool' if (role == 'user' and has_tool_result and not has_non_tool_result) else role),
            origin_kind=okind, origin_detail=odetail,
            native_item_id=item_id, parent_item_id=parent_item,
            timestamp=ts_iso, timestamp_ms=ts_ms, duration_ms=dur_ms,
            sender_session_key=sender_key,
            model=row_model if isinstance(row_model, str) else None,
            stop_reason=stop_reason,
            input_tokens=in_tok, output_tokens=out_tok,
            cache_read_tokens=cr_tok, cache_write_tokens=cw_tok, reasoning_tokens=reas_tok,
            cost_usd=cost_usd,
            text_preview=joined_text[:300] if joined_text else None,
            source_line=line_no,
            blocks=blocks,
        ))

    if not turns and not native_id:
        return None
    if is_excluded_path(cwd):
        return None

    # Canonical native_id: for subagents, bind to parent/agent-<id> so worker keys are unique
    # and automatically link parent_native_id -> parent session!
    final_native_id = native_id or Path(source_ref).stem
    if detected_agent_id:
        if not detected_parent and native_id and native_id != detected_agent_id:
            detected_parent = native_id
        final_native_id = f"{detected_parent or 'orphan'}/agent-{detected_agent_id}"

    bundle = SessionBundle(
        harness='claude',
        host=host,
        native_id=final_native_id,
        source_origin=source_origin,
        source_ref=source_ref,
        agent_id=detected_agent_id,
        agent_role=agent_role,
        parent_native_id=detected_parent,
        fork_from_native_id=fork_from,
        cwd=cwd,
        title=title,
        model=model,
        meta=meta,
        turns=turns,
        tool_calls=tool_calls,
        links=links,
        issues=issues,
    )
    for tc in tool_calls:
        if tc.spawned_session_key:
            bundle.links.append((bundle.session_key, tc.spawned_session_key, 'subagent', tc.call_id))
    return bundle


def parse_claude_jsonl_bytes(
    raw_bytes: bytes,
    *,
    host: str,
    source_origin: str,
    source_ref: str,
    meta_sidecar: dict[str, Any] | None = None,
) -> SessionBundle | None:
    p = Path(source_ref)
    agent_id = None
    parent_nid = None
    default_nid = p.stem
    if p.stem.startswith('agent-'):
        agent_id = p.stem[6:]
        # Layout: <project>/<parent-uuid>/subagents/agent-<id>.jsonl or .../subagents/workflows/<run>/agent-<id>.jsonl
        parts = p.parts
        if 'subagents' in parts:
            idx = parts.index('subagents')
            if idx > 0:
                parent_nid = parts[idx - 1]
        default_nid = parent_nid or p.stem

    def gen():
        for i, line in enumerate(raw_bytes.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except ValueError:
                continue

    return parse_claude_records(
        gen(),
        host=host,
        source_origin=source_origin,
        source_ref=source_ref,
        default_native_id=default_nid,
        agent_id=agent_id,
        parent_native_id=parent_nid,
        meta_sidecar=meta_sidecar,
    )
