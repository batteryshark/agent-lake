"""Ingest ongoing ACap SQLite archives directly into the unified session-lake tables."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Iterator

from lake.policy import classify_user_text, is_excluded_path, strip_opaque
from lake.parsers.common import (
    ArtifactRecord,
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

HARNESS_MAP = {
    'claude-cli': 'claude',
    'claude-desktop': 'claude',
    'codex-cli': 'codex',
    'codex-desktop': 'codex',
    'opencode': 'opencode',
    'antigravity-cli': 'antigravity',
    'antigravity-desktop': 'antigravity',
}


def parse_acap_sqlite(path: Path, *, host: str) -> Iterator[SessionBundle]:
    """Read `latest` view of an ACap archive SQLite DB and yield normalized SessionBundles."""
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    try:
        sessions_rows = conn.execute(
            "SELECT source, session_id, data FROM latest WHERE kind = 'session' ORDER BY source, session_id"
        ).fetchall()

        for srow in sessions_rows:
            source = srow['source']
            harness = HARNESS_MAP.get(source, source)
            sid = srow['session_id']
            sdata = json.loads(srow['data'])
            cwd = sdata.get('directory')
            if is_excluded_path(cwd):
                continue

            parent_id = sdata.get('parent_id')
            fork_id = sdata.get('fork_session_id') or sdata.get('forked_from_id')
            title = sdata.get('title') or (sdata.get('thread') or {}).get('title')
            model = sdata.get('model') or (sdata.get('thread') or {}).get('model')
            agent_id = sdata.get('agentId') or sdata.get('agent_nickname')
            agent_role = sdata.get('agentType') or sdata.get('agent_role') or sdata.get('agent_name') or sdata.get('agent')
            s_iso, s_ms = parse_timestamp(sdata.get('time_created') or sdata.get('created_time') or sdata.get('timestamp'))

            ev_rows = conn.execute("""
                SELECT item_id, ordinal, slot, kind, seq, data
                FROM latest
                WHERE source = ? AND session_id = ? AND kind NOT IN ('session', 'project', 'instruction', 'memory')
                ORDER BY seq, ordinal, slot
            """, (source, sid)).fetchall()

            turns: list[TurnRecord] = []
            tool_calls: list[ToolCallRecord] = []
            tool_by_cid: dict[str, ToolCallRecord] = {}
            seq_out = 0
            seen_usage_ids: set[str] = set()
            last_codex_tot: dict[str, int] = {}

            for er in ev_rows:
                ekind = er['kind']
                data = json.loads(er['data'])
                payload = data.get('payload') if isinstance(data.get('payload'), dict) else {}
                ts_iso, ts_ms = parse_timestamp(data.get('timestamp') or data.get('created') or data.get('created_ns'))
                masked_flag = 1 if data.get('credential_masked') else 0

                # Handle Codex token metadata rows cleanly
                if ekind == 'metadata' and harness == 'codex':
                    ptype = payload.get('type')
                    if data.get('type') == 'token_usage_record' and isinstance(payload.get('usage'), dict):
                        u = payload['usage']
                        if turns and turns[-1].role == 'assistant' and turns[-1].input_tokens is None:
                            turns[-1].input_tokens = int_or_none(u.get('input_tokens'))
                            turns[-1].output_tokens = int_or_none(u.get('output_tokens'))
                            turns[-1].cache_read_tokens = int_or_none(u.get('cached_input_tokens'))
                            turns[-1].reasoning_tokens = int_or_none(u.get('reasoning_output_tokens'))
                        continue
                    if ptype == 'token_count' and isinstance(payload.get('info'), dict):
                        info = payload['info']
                        last_u = info.get('last_token_usage')
                        tot_u = info.get('total_token_usage')
                        if isinstance(last_u, dict):
                            tot_k = {k: int_or_none(tot_u.get(k)) or 0 for k in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens')} if isinstance(tot_u, dict) else {}
                            if not tot_k or tot_k != last_codex_tot:
                                if tot_k:
                                    last_codex_tot = tot_k
                                if turns and turns[-1].role == 'assistant' and turns[-1].input_tokens is None:
                                    turns[-1].input_tokens = int_or_none(last_u.get('input_tokens'))
                                    turns[-1].output_tokens = int_or_none(last_u.get('output_tokens'))
                                    turns[-1].cache_read_tokens = int_or_none(last_u.get('cached_input_tokens'))
                                    turns[-1].reasoning_tokens = int_or_none(last_u.get('reasoning_output_tokens'))
                        continue
                    continue

                if ekind in ('metadata', 'queued', 'artifact', 'goal', 'workflow'):
                    continue

                # Extract token usage on Claude & OpenCode turns
                in_t = out_t = cr_t = cw_t = reas_t = None
                cost_usd = None
                if harness == 'claude' and isinstance(data.get('usage'), dict):
                    mid = data.get('id')
                    if not mid or mid not in seen_usage_ids:
                        if mid:
                            seen_usage_ids.add(mid)
                        u = data['usage']
                        in_t = int_or_none(u.get('input_tokens'))
                        out_t = int_or_none(u.get('output_tokens'))
                        cr_t = int_or_none(u.get('cache_read_input_tokens'))
                        cw_t = int_or_none(u.get('cache_creation_input_tokens'))
                        od = u.get('output_tokens_details')
                        if isinstance(od, dict):
                            reas_t = int_or_none(od.get('thinking_tokens') or od.get('reasoning_tokens'))
                        cost_usd = float_or_none(data.get('costUSD'))
                elif harness == 'opencode' and isinstance(payload.get('tokens'), dict):
                    t = payload['tokens']
                    in_t = int_or_none(t.get('input'))
                    out_t = int_or_none(t.get('output'))
                    reas_t = int_or_none(t.get('reasoning'))
                    cache = t.get('cache') if isinstance(t.get('cache'), dict) else {}
                    cr_t = int_or_none(cache.get('read'))
                    cw_t = int_or_none(cache.get('write'))
                    cost_usd = float_or_none(payload.get('cost'))

                row_model = data.get('model')
                if not row_model and isinstance(payload.get('model'), dict):
                    row_model = payload['model'].get('id')
                elif not row_model and isinstance(payload.get('model'), str):
                    row_model = payload['model']

                seq_out += 1
                if ekind == 'thinking':
                    ttext = payload.get('text') or ''
                    if not ttext and isinstance(payload.get('summary'), list):
                        ttext = '\n\n'.join(x.get('text', '') for x in payload['summary'] if isinstance(x, dict) and x.get('text'))
                    if not ttext and payload.get('summary_text'):
                        st = payload['summary_text']
                        ttext = '\n\n'.join(st) if isinstance(st, list) else str(st)
                    tk = 'summary' if (payload.get('type') == 'thinking_summary' or 'summary' in payload or 'summary_text' in payload) else 'full'
                    bk = 'thinking_summary' if tk == 'summary' else 'thinking'
                    turns.append(TurnRecord(
                        seq=seq_out, role='assistant', origin_kind='agent', origin_detail=f'acap-{harness}-thinking',
                        native_item_id=er['item_id'], timestamp=ts_iso, timestamp_ms=ts_ms,
                        model=str(row_model) if row_model else None,
                        input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                        cost_usd=cost_usd, text_preview=ttext[:300],
                        blocks=[BlockRecord(ordinal=0, kind=bk, text=ttext, thinking_kind=tk, credential_masked=masked_flag)],
                    ))
                elif ekind == 'message':
                    txt = payload.get('text') or payload.get('message') or ''
                    if not txt and isinstance(payload.get('content'), list):
                        txt = '\n'.join(
                            (c.get('text') or c.get('input_text') or c.get('output_text') or '')
                            for c in payload['content'] if isinstance(c, dict)
                        )
                    role = data.get('role') or payload.get('role') or data.get('type') or 'unknown'
                    if role == 'synthetic':
                        role = 'system'
                    sender_key = None
                    if data.get('type') == 'synthetic' or data.get('isMeta'):
                        okind, odetail = 'automation', f'acap-{harness}-synthetic'
                    elif role == 'user':
                        meta = payload.get('metadata') if isinstance(payload.get('metadata'), dict) else {}
                        ch = meta.get('openchamber') if isinstance(meta.get('openchamber'), dict) else {}
                        if 'promptedBy' in ch:
                            okind, odetail = 'relay', 'acap-openchamber-relay'
                            pb = ch['promptedBy']
                            if isinstance(pb, dict) and pb.get('sessionID'):
                                sender_key = make_session_key(harness, host, pb['sessionID'])
                        else:
                            okind, odetail = classify_user_text(txt)
                    elif role == 'assistant':
                        okind, odetail = 'agent', f'acap-{harness}-assistant'
                    else:
                        okind, odetail = 'automation', f'acap-{harness}-{role}'
                    turns.append(TurnRecord(
                        seq=seq_out, role=str(role), origin_kind=okind, origin_detail=odetail,
                        native_item_id=er['item_id'], parent_item_id=data.get('parentUuid'),
                        timestamp=ts_iso, timestamp_ms=ts_ms, sender_session_key=sender_key,
                        model=str(row_model) if row_model else None,
                        stop_reason=data.get('stop_reason'),
                        input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                        cost_usd=cost_usd, text_preview=str(txt)[:300],
                        blocks=[BlockRecord(ordinal=0, kind='text', text=str(txt), credential_masked=masked_flag)],
                    ))
                elif ekind == 'tool_call':
                    cid = str(data.get('call_id') or payload.get('id') or payload.get('call_id') or f'{er["item_id"]}:{er["ordinal"]}')
                    tname = str(payload.get('name') or payload.get('type') or 'unknown')
                    args = payload.get('input') if 'input' in payload else payload.get('arguments')
                    args_s = args if isinstance(args, str) else safe_json(strip_opaque(args))
                    tc = ToolCallRecord(
                        call_id=cid, tool_name=tname, request_seq=seq_out, started_ms=ts_ms,
                        arguments_json=args_s, status='pending', credential_masked=masked_flag,
                    )
                    tool_calls.append(tc)
                    tool_by_cid[cid] = tc
                    turns.append(TurnRecord(
                        seq=seq_out, role='assistant', origin_kind='agent', origin_detail=f'acap-{harness}-tool-call',
                        native_item_id=er['item_id'], timestamp=ts_iso, timestamp_ms=ts_ms,
                        model=str(row_model) if row_model else None,
                        input_tokens=in_t, output_tokens=out_t, cache_read_tokens=cr_t, cache_write_tokens=cw_t, reasoning_tokens=reas_t,
                        blocks=[BlockRecord(ordinal=0, kind='tool_call', call_id=cid, tool_name=tname, raw_json=args_s, credential_masked=masked_flag)],
                    ))
                elif ekind == 'tool_result':
                    cid = str(data.get('call_id') or payload.get('tool_use_id') or payload.get('id') or payload.get('call_id') or '')
                    out_txt = payload.get('full_output') or payload.get('output') or ''
                    if not out_txt:
                        c = payload.get('content')
                        if isinstance(c, str):
                            out_txt = c
                        elif isinstance(c, list):
                            out_txt = '\n'.join(x.get('text', '') for x in c if isinstance(x, dict) and x.get('text'))
                    err_obj = payload.get('error')
                    err_txt = err_obj.get('message') if isinstance(err_obj, dict) else (str(err_obj) if err_obj else None)
                    tmeta = payload.get('metadata') if isinstance(payload.get('metadata'), dict) else {}
                    exit_code = int_or_none(payload.get('exit_code') if 'exit_code' in payload else tmeta.get('exit'))
                    is_err = 1 if (payload.get('is_error') or payload.get('status') == 'error' or err_txt or (exit_code is not None and exit_code != 0)) else 0
                    tc = tool_by_cid.get(cid) if cid else None
                    tname = (tc.tool_name if tc else None) or str(payload.get('name') or 'unknown')
                    if tc is not None:
                        tc.response_seq = seq_out
                        tc.completed_ms = ts_ms
                        tc.output_text = str(out_txt)
                        tc.is_error = is_err
                        tc.status = 'error' if is_err else 'completed'
                        tc.exit_code = exit_code
                        if err_txt:
                            tc.error_text = err_txt
                        tc.credential_masked = tc.credential_masked or masked_flag
                    else:
                        tool_calls.append(ToolCallRecord(
                            call_id=cid or None, tool_name=tname, response_seq=seq_out, completed_ms=ts_ms,
                            output_text=str(out_txt), status='error' if is_err else 'completed',
                            is_error=is_err, exit_code=exit_code, error_text=err_txt, credential_masked=masked_flag,
                        ))
                    turns.append(TurnRecord(
                        seq=seq_out, role='tool', origin_kind='tool', origin_detail=f'acap-{harness}-tool-result',
                        native_item_id=er['item_id'], timestamp=ts_iso, timestamp_ms=ts_ms,
                        blocks=[BlockRecord(ordinal=0, kind='tool_result', text=str(out_txt or err_txt or ''), call_id=cid or None, tool_name=tname, credential_masked=masked_flag)],
                    ))
                elif ekind in ('error', 'compaction', 'media'):
                    txt = payload.get('text') or payload.get('message') or payload.get('summary') or (payload.get('error', {}).get('message') if isinstance(payload.get('error'), dict) else str(payload.get('error') or ''))
                    turns.append(TurnRecord(
                        seq=seq_out, role=ekind if ekind != 'media' else 'user', origin_kind='automation' if ekind != 'media' else 'human',
                        origin_detail=f'acap-{harness}-{ekind}', native_item_id=er['item_id'],
                        timestamp=ts_iso, timestamp_ms=ts_ms,
                        blocks=[BlockRecord(ordinal=0, kind=ekind, text=str(txt) if txt else None, media_mime=payload.get('mime'), credential_masked=masked_flag)],
                    ))
                else:
                    seq_out -= 1

            if not turns:
                continue
            yield SessionBundle(
                harness=harness, host=host, native_id=sid,
                source_origin='acap', source_ref=f'{path}#{source}:{sid}',
                agent_id=str(agent_id) if agent_id else None,
                agent_role=str(agent_role) if agent_role else None,
                parent_native_id=str(parent_id) if parent_id else None,
                fork_from_native_id=str(fork_id) if fork_id else None,
                cwd=cwd, title=title, model=str(model) if model else None,
                started_at=s_iso, started_ms=s_ms,
                turns=turns, tool_calls=tool_calls,
            )
    finally:
        conn.close()


def parse_acap_artifacts(path: Path, *, host: str) -> Iterator[ArtifactRecord]:
    """Extract harness-owned artifacts (memory, brain artifacts, goals, instructions, workflows) from ACap."""
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # An artifact may not name its folder, so also drop those of sessions in excluded folders.
        excluded = set()
        for row in conn.execute("SELECT source, session_id, data FROM latest WHERE kind = 'session'"):
            if is_excluded_path(json.loads(row['data']).get('directory')):
                excluded.add((row['source'], row['session_id']))
        kind_map = {
            'memory': 'memory',
            'artifact': 'brain_artifact',
            'goal': 'goal',
            'instruction': 'instruction',
            'workflow': 'workflow_summary',
        }
        for row in conn.execute(
            "SELECT source, session_id, item_id, slot, kind, data FROM latest WHERE kind IN ('memory','artifact','goal','instruction','workflow')"
        ):
            if (row['source'], row['session_id']) in excluded:
                continue
            harness = HARNESS_MAP.get(row['source'], row['source'])
            akind = kind_map[row['kind']]
            try:
                data = json.loads(row['data'])
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            sid = row['session_id']
            skey = make_session_key(harness, host, sid) if sid else None
            cwd = data.get('project_id') or data.get('directory')
            name = str(data.get('name') or data.get('key') or data.get('goal_id') or data.get('workflow') or row['item_id'] or akind)
            text = (
                data.get('text')
                or data.get('raw_memory')
                or data.get('objective')
                or data.get('value')
                or data.get('summary')
                or safe_json(strip_opaque(data))
                or ''
            )
            if not isinstance(text, str):
                text = safe_json(text) or ''
            if not text.strip():
                continue
            ts_iso, _ = parse_timestamp(data.get('updatedAt') or data.get('updated_at_ms') or data.get('generated_at') or data.get('time_created'))
            yield ArtifactRecord(
                harness=harness, host=host, artifact_kind=akind, name=name,
                content_text=text, source_origin='acap', source_ref=f'{path}#{row["source"]}:{row["kind"]}:{row["item_id"]}',
                session_key=skey, cwd=cwd if isinstance(cwd, str) else None,
                relative_path=row['slot'] or name, updated_at=ts_iso,
            )
    finally:
        conn.close()
