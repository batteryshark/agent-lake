"""Query CLI for session-lake and its companion FTS5 search index.

Opens both session-lake.sqlite and session-lake-fts.sqlite strictly read-only.
CPU-only by default, with an optional HTTP reranker hook (--rerank-url) compatible
with llama.cpp, vLLM, Cohere, and HuggingFace TEI rerank endpoints.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from lake.paths import default_fts_db, default_lake_db
from lake.search.query import (
    HL_END, HL_START, SEARCH_MODES, open_readonly, search_artifacts, search_blocks, search_tools,
)
from lake.search.rerank import (
    DEFAULT_LLAMA_SWAP_RERANK_URL, DEFAULT_RERANK_MAX_CHARS, DEFAULT_RERANK_MODEL,
    rerank_candidates, resolve_abstain_threshold,
)

DEFAULT_LAKE_DB = default_lake_db()
DEFAULT_FTS_DB = default_fts_db()


# ---------------------------------------------------------------------------
# Terminal & formatting helpers
# ---------------------------------------------------------------------------

class Style:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f'\033[{code}m{text}\033[0m'

    def bold(self, s: str) -> str:
        return self.wrap(s, '1')

    def dim(self, s: str) -> str:
        return self.wrap(s, '2')

    def cyan(self, s: str) -> str:
        return self.wrap(s, '36')

    def green(self, s: str) -> str:
        return self.wrap(s, '32')

    def yellow(self, s: str) -> str:
        return self.wrap(s, '33')

    def red(self, s: str) -> str:
        return self.wrap(s, '31')

    def magenta(self, s: str) -> str:
        return self.wrap(s, '35')

    def highlight_snippet(self, snippet: str) -> str:
        if not snippet:
            return ''
        s = re.sub(r'\s+', ' ', snippet).strip()
        if self.enabled:
            return s.replace(HL_START, '\033[1;33m').replace(HL_END, '\033[0m')
        return s.replace(HL_START, '[[').replace(HL_END, ']]')


def clean_snippet_json(snippet: str) -> str:
    if not snippet:
        return ''
    return re.sub(r'\s+', ' ', snippet).strip().replace(HL_START, '[[').replace(HL_END, ']]')


def fmt_duration(ms: int | None) -> str:
    if ms is None or ms < 0:
        return '-'
    if ms < 1000:
        return f'{ms}ms'
    s = ms / 1000.0
    if s < 60:
        return f'{s:.1f}s'
    m, sec = divmod(int(s), 60)
    if m < 60:
        return f'{m}m{sec:02d}s'
    h, m = divmod(m, 60)
    return f'{h}h{m:02d}m'


def fmt_bytes(n: int | None) -> str:
    if n is None:
        return '-'
    val = float(n)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if val < 1024.0 or unit == 'GB':
            return f'{val:.0f}{unit}' if unit == 'B' else f'{val:.1f}{unit}'
        val /= 1024.0
    return f'{n}B'


def fmt_ts(ts: str | None) -> str:
    if not ts:
        return '-'
    return ts[:19].replace('T', ' ')


def clip_text(s: str | None, limit: int) -> str:
    if not s:
        return ''
    if limit <= 0 or len(s) <= limit:
        return s
    return s[:limit] + f'\n... [{len(s) - limit:,} more chars truncated]'


def print_table(headers: list[str], rows: list[list[str]], right_align: set[int] | None = None) -> None:
    right_align = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in right_align:
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return '  '.join(parts).rstrip()

    print(fmt_row(headers))
    print('  '.join('-' * w for w in widths))
    for row in rows:
        print(fmt_row(row))


def resolve_session_key(lake: sqlite3.Connection, query_key: str) -> str:
    row = lake.execute('SELECT session_key FROM sessions WHERE session_key = ?', (query_key,)).fetchone()
    if row:
        return row['session_key']

    rows = lake.execute(
        'SELECT session_key, harness, host, project_name, started_at FROM sessions '
        'WHERE native_id = ? ORDER BY started_ms DESC LIMIT 20',
        (query_key,),
    ).fetchall()
    if len(rows) == 1:
        return rows[0]['session_key']
    if len(rows) > 1:
        lines = [f'Ambiguous native_id {query_key!r}; matches:']
        for r in rows:
            lines.append(f"  {r['session_key']}  ({r['project_name'] or '-'}, {fmt_ts(r['started_at'])})")
        raise SystemExit('\n'.join(lines))

    rows = lake.execute(
        'SELECT session_key, harness, host, project_name, started_at FROM sessions '
        'WHERE session_key LIKE ? ORDER BY started_ms DESC LIMIT 20',
        (f'%{query_key}%',),
    ).fetchall()
    if len(rows) == 1:
        return rows[0]['session_key']
    if len(rows) > 1:
        lines = [f'Ambiguous session pattern {query_key!r}; matches (showing up to 20):']
        for r in rows:
            lines.append(f"  {r['session_key']}  ({r['project_name'] or '-'}, {fmt_ts(r['started_at'])})")
        raise SystemExit('\n'.join(lines))

    raise SystemExit(f'Error: session not found: {query_key}')


# ---------------------------------------------------------------------------
# Subcommand: projects
# ---------------------------------------------------------------------------

def cmd_projects(args: argparse.Namespace, style: Style) -> int:
    lake = open_readonly(args.lake_db, 'session-lake')
    try:
        where = []
        params: list[Any] = []
        if args.harness:
            where.append('LOWER(harness) = LOWER(?)')
            params.append(args.harness)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ''
        params.append(args.limit)

        rows = lake.execute(
            f"""
            SELECT
                COALESCE(project_name, '(none)') AS project_name,
                COUNT(*) AS sessions,
                GROUP_CONCAT(DISTINCT harness) AS harnesses,
                SUM(COALESCE(turn_count, 0)) AS turns,
                SUM(COALESCE(human_message_count, 0)) AS human_msgs,
                SUM(COALESCE(tool_call_count, 0)) AS tool_calls,
                SUM(COALESCE(thinking_block_count, 0)) AS thinking_blocks,
                ROUND(COALESCE(SUM(cost_usd), 0), 2) AS cost_usd,
                MIN(started_at) AS first_at,
                MAX(started_at) AS last_at
            FROM sessions
            {where_sql}
            GROUP BY COALESCE(project_name, '(none)')
            ORDER BY sessions DESC, turns DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        if args.json:
            print(json.dumps([dict(r) for r in rows], indent=2))
            return 0

        if not rows:
            print('No projects found.')
            return 0

        headers = ['Project', 'Sessions', 'Turns', 'Human', 'Tools', 'Thinking', 'Harnesses', 'Last Active']
        table_rows = [
            [
                r['project_name'],
                f"{r['sessions']:,}",
                f"{r['turns']:,}",
                f"{r['human_msgs']:,}",
                f"{r['tool_calls']:,}",
                f"{r['thinking_blocks']:,}",
                r['harnesses'] or '-',
                fmt_ts(r['last_at']),
            ]
            for r in rows
        ]
        print_table(headers, table_rows, right_align={1, 2, 3, 4, 5})
        return 0
    finally:
        lake.close()


# ---------------------------------------------------------------------------
# Subcommand: search
# ---------------------------------------------------------------------------

def cmd_search(args: argparse.Namespace, style: Style) -> int:
    t0 = time.monotonic()
    raw_query = ' '.join(args.query).strip()
    mode = getattr(args, 'mode', 'auto')
    rerank_flag = bool(getattr(args, 'rerank', False))
    abstain_flag = bool(getattr(args, 'abstain', False))
    explicit_min_score = getattr(args, 'min_score', None)
    strict_guard = not bool(getattr(args, 'no_strict_guard', False))

    rerank_url = args.rerank_url or os.environ.get('SESSION_LAKE_RERANK_URL')
    rerank_model = args.rerank_model or os.environ.get('SESSION_LAKE_RERANK_MODEL')
    if (rerank_flag or abstain_flag or explicit_min_score is not None) and not rerank_url:
        rerank_url = DEFAULT_LLAMA_SWAP_RERANK_URL
    if rerank_url and not rerank_model:
        rerank_model = DEFAULT_RERANK_MODEL
    rerank_max_chars = getattr(args, 'rerank_max_chars', DEFAULT_RERANK_MAX_CHARS)
    use_rerank = bool(rerank_url)
    min_score = resolve_abstain_threshold(rerank_model, explicit_min_score, abstain_flag) if use_rerank else None
    fetch_k = max(args.rerank_top, args.limit) if use_rerank else args.limit

    fts = open_readonly(args.fts_db, 'FTS5 search index')
    try:
        scope = args.scope
        results: list[dict[str, Any]] = []
        if scope == 'blocks':
            results = search_blocks(
                fts, raw_query,
                project=args.project, harness=args.harness,
                origin=args.origin, kind=args.kind,
                limit=fetch_k, include_preview=use_rerank,
                mode=mode,
            )
        elif scope in ('tools', 'errors'):
            results = search_tools(
                fts, raw_query,
                errors_only=(scope == 'errors'),
                project=args.project, harness=args.harness,
                limit=fetch_k, include_preview=use_rerank,
                mode=mode,
            )
        elif scope == 'artifacts':
            results = search_artifacts(
                fts, raw_query,
                lake_db=args.lake_db, project=args.project,
                harness=args.harness, artifact_kind=None,
                limit=fetch_k, include_preview=use_rerank,
                mode=mode,
            )
        elif scope == 'all':
            per_k = fetch_k
            b_res = search_blocks(
                fts, raw_query,
                project=args.project, harness=args.harness,
                origin=args.origin, kind=args.kind,
                limit=per_k, include_preview=use_rerank,
                mode=mode,
            )
            if args.origin or args.kind:
                results = b_res
            else:
                t_res = search_tools(
                    fts, raw_query,
                    errors_only=False, project=args.project,
                    harness=args.harness, limit=per_k, include_preview=use_rerank,
                    mode=mode,
                )
                a_res = search_artifacts(
                    fts, raw_query,
                    lake_db=args.lake_db, project=args.project,
                    harness=args.harness, artifact_kind=None,
                    limit=per_k, include_preview=use_rerank,
                    mode=mode,
                )
                results = sorted(b_res + t_res + a_res, key=lambda r: r['bm25_score'])[:fetch_k]
    finally:
        fts.close()

    rerank_meta: dict[str, Any] = {
        'rerank_fallback': False,
        'abstained': False,
        'min_score': min_score,
        'filtered_below_threshold': 0,
        'top_rerank_score': None,
    }
    if use_rerank and results:
        results = rerank_candidates(
            raw_query,
            results,
            rerank_url=rerank_url,
            rerank_model=rerank_model,
            limit=args.limit,
            rerank_max_chars=rerank_max_chars,
            min_score=min_score,
            strict_guard=strict_guard,
            fallback_on_error=True,
            meta_out=rerank_meta,
        )
    else:
        results = results[:args.limit]

    elapsed_ms = (time.monotonic() - t0) * 1000.0

    # Strip internal preview fields before outputting.
    clean_results = []
    for r in results:
        d = {k: v for k, v in r.items() if not k.endswith('_preview')}
        d['snippet'] = clean_snippet_json(d.get('snippet', ''))
        clean_results.append(d)

    if args.json:
        payload = {
            'query': raw_query,
            'scope': args.scope,
            'mode': mode,
            'reranked': use_rerank and not rerank_meta['rerank_fallback'],
            'rerank_model': rerank_model if use_rerank else None,
            'rerank_fallback': rerank_meta['rerank_fallback'],
            'abstained': rerank_meta['abstained'],
            'min_score': rerank_meta['min_score'],
            'filtered_below_threshold': rerank_meta['filtered_below_threshold'],
            'top_rerank_score': rerank_meta['top_rerank_score'],
            'elapsed_ms': round(elapsed_ms, 2),
            'count': len(clean_results),
            'results': clean_results,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not results:
        if rerank_meta['abstained']:
            top_s = rerank_meta['top_rerank_score']
            print(
                f'Abstained for {raw_query!r}: 0/{rerank_meta["filtered_below_threshold"]} candidate(s) '
                f'cleared min_score={min_score} (top rerank={top_s:.4f}, model={rerank_model}, {elapsed_ms:.1f}ms).'
            )
            return 0
        print(f'No matches for {raw_query!r} (scope={args.scope}, mode={mode}, {elapsed_ms:.1f}ms).')
        return 0

    if use_rerank and not rerank_meta['rerank_fallback']:
        thr_tag = f' min_score={min_score}' if min_score is not None else ''
        rr_tag = f' + reranked({rerank_model}{thr_tag})'
    elif rerank_meta['rerank_fallback']:
        rr_tag = ' + BM25 fallback (reranker unreachable)'
    else:
        rr_tag = ''
    print(style.dim(f'{len(results)} result(s) for {raw_query!r} [scope={args.scope}, mode={mode}{rr_tag}] in {elapsed_ms:.1f}ms\n'))

    for idx, r in enumerate(results, 1):
        score_str = f"bm25={r['bm25_score']:.2f}"
        if 'rerank_score' in r:
            score_str = f"rerank={r['rerank_score']:.4f} {score_str}"

        sc = r['scope']
        if sc == 'blocks':
            proj = r.get('project_name') or '-'
            turn_tag = f"turn={r['turn_seq']}"
            header = (
                f"{style.bold(f'{idx}.')} {style.cyan(r['session_key'])} "
                f"{style.dim(turn_tag)} "
                f"[{style.green(r['harness'])}/{r['host']} | proj={style.magenta(proj)} | "
                f"{r['origin_kind']}/{r['block_kind']} | {fmt_ts(r['started_at'])}] "
                f"{style.dim(score_str)}"
            )
            print(header)
            print('   ' + style.highlight_snippet(r['snippet']))
        elif sc in ('tools', 'errors'):
            proj = r.get('project_name') or '-'
            status_tag = style.red('ERROR') if r['is_error'] else style.green(r['status'])
            header = (
                f"{style.bold(f'{idx}.')} {style.cyan(r['session_key'])} "
                f"tool={style.yellow(r['tool_name'])}({r['canonical_tool']}) [{status_tag}] "
                f"[{r['harness']}/{r['host']} | proj={style.magenta(proj)}] "
                f"{style.dim(score_str)}"
            )
            print(header)
            print('   ' + style.highlight_snippet(r['snippet']))
        else:
            header = (
                f"{style.bold(f'{idx}.')} artifact#{r['artifact_id']} "
                f"{style.yellow(r['name'])} [{style.green(r['harness'])}/{r['host']} | {r['artifact_kind']}] "
                f"{style.dim(score_str)}"
            )
            if r.get('relative_path'):
                header += f"\n   {style.dim(r['relative_path'])}"
            if r.get('session_key'):
                header += f"  {style.cyan(r['session_key'])}"
            print(header)
            print('   ' + style.highlight_snippet(r['snippet']))
        print()

    return 0


# ---------------------------------------------------------------------------
# Subcommand: show
# ---------------------------------------------------------------------------

def parse_turn_range(spec: str | None) -> tuple[int | None, int | None]:
    if not spec:
        return None, None
    s = spec.strip()
    if ':' not in s:
        val = int(s)
        return val, val
    a, b = s.split(':', 1)
    start = int(a) if a.strip() else None
    end = int(b) if b.strip() else None
    return start, end


def cmd_show(args: argparse.Namespace, style: Style) -> int:
    lake = open_readonly(args.lake_db, 'session-lake')
    try:
        skey = resolve_session_key(lake, args.session_key)
        sess = dict(lake.execute('SELECT * FROM sessions WHERE session_key = ?', (skey,)).fetchone())
        t_start, t_end = parse_turn_range(args.turns)

        turn_where = ['session_key = ?']
        turn_params: list[Any] = [skey]
        if t_start is not None:
            turn_where.append('seq >= ?')
            turn_params.append(t_start)
        if t_end is not None:
            turn_where.append('seq <= ?')
            turn_params.append(t_end)

        if args.tools_only:
            tool_sql = f"""
                SELECT ti.*, t.seq AS request_seq, t.timestamp AS request_ts
                FROM tool_invocations ti
                LEFT JOIN turns t ON t.turn_id = ti.request_turn_id
                WHERE ti.session_key = ?
                  {'AND t.seq >= ?' if t_start is not None else ''}
                  {'AND t.seq <= ?' if t_end is not None else ''}
                ORDER BY COALESCE(t.seq, 0), ti.invocation_id
            """
            t_params: list[Any] = [skey]
            if t_start is not None:
                t_params.append(t_start)
            if t_end is not None:
                t_params.append(t_end)
            tools = [dict(r) for r in lake.execute(tool_sql, t_params).fetchall()]

            if args.json:
                print(json.dumps({'session': sess, 'tool_invocations': tools}, indent=2))
                return 0

            print_session_header(sess, style)
            print(style.bold(f'\nTool invocations ({len(tools)}):\n'))
            for ti in tools:
                st = style.red(f"ERROR (exit={ti['exit_code']})") if ti['is_error'] else style.green(ti['status'])
                seq_s = f"turn={ti['request_seq']}" if ti['request_seq'] is not None else 'turn=?'
                print(
                    f"  [{seq_s}] {style.yellow(ti['tool_name'])} ({ti['canonical_tool']}) "
                    f"[{st}] {fmt_duration(ti['duration_ms'])} {style.dim(fmt_ts(ti['request_ts']))}"
                )
                if ti['arguments_json']:
                    print('    args: ' + clip_text(ti['arguments_json'], args.max_chars).replace('\n', '\n          '))
                if ti['error_text']:
                    print('    ' + style.red('err:  ') + clip_text(ti['error_text'], args.max_chars).replace('\n', '\n          '))
                elif ti['output_text']:
                    print('    out:  ' + clip_text(ti['output_text'], args.max_chars).replace('\n', '\n          '))
                print()
            return 0

        turns = [
            dict(r)
            for r in lake.execute(
                f"SELECT * FROM turns WHERE {' AND '.join(turn_where)} ORDER BY seq",
                turn_params,
            ).fetchall()
        ]
        turn_ids = [t['turn_id'] for t in turns]
        blocks_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if turn_ids:
            # Fetch in chunks of 900 to stay well below SQLite variable limit.
            for i in range(0, len(turn_ids), 900):
                chunk = turn_ids[i:i + 900]
                ph = ','.join('?' for _ in chunk)
                for b in lake.execute(
                    f'SELECT * FROM blocks WHERE turn_id IN ({ph}) ORDER BY turn_id, ordinal',
                    chunk,
                ):
                    blocks_by_turn[b['turn_id']].append(dict(b))

        for t in turns:
            t_blocks = blocks_by_turn.get(t['turn_id'], [])
            if args.json and not args.thinking:
                t['blocks'] = [b for b in t_blocks if b['kind'] not in ('thinking', 'thinking_summary', 'thinking_redacted')]
            else:
                t['blocks'] = t_blocks

        if args.json:
            print(json.dumps({'session': sess, 'turns': turns}, indent=2))
            return 0

        print_session_header(sess, style)
        print()
        for t in turns:
            role_lbl = style.cyan(t['role']) if t['role'] == 'assistant' else style.green(t['role'])
            turn_hdr = f"--- Turn {t['seq']}"
            hdr = (
                f"{style.bold(turn_hdr)} "
                f"[{role_lbl} / {t['origin_kind']}] "
                f"{style.dim(fmt_ts(t['timestamp']))}"
            )
            if t['model']:
                hdr += f" {style.dim(t['model'])}"
            print(hdr)

            for b in t['blocks']:
                bk = b['kind']
                txt = b['text'] or ''
                if bk in ('thinking', 'thinking_summary'):
                    if args.thinking:
                        tag = f'[{bk}:{b["thinking_kind"] or "visible"}]'
                        print(style.magenta(tag))
                        print(clip_text(txt, args.max_chars))
                    else:
                        print(style.dim(f'  [{bk}: {len(txt):,} chars — pass --thinking to expand]'))
                elif bk == 'thinking_redacted':
                    print(style.dim('  [thinking_redacted]'))
                elif bk == 'tool_call':
                    raw_preview = clip_text(b['raw_json'] or '', 300)
                    print(style.yellow(f"  [tool_call: {b['tool_name'] or '?'}] ") + style.dim(raw_preview))
                elif bk == 'tool_result':
                    print(style.dim(f"  [tool_result: {b['tool_name'] or ''} ({len(txt):,} chars)]"))
                    if txt:
                        print('  ' + clip_text(txt, min(args.max_chars, 1200)).replace('\n', '\n  '))
                elif bk == 'error':
                    print(style.red(f'  [error] {clip_text(txt, args.max_chars)}'))
                else:
                    if txt:
                        print(clip_text(txt, args.max_chars))
            print()
        return 0
    finally:
        lake.close()


def print_session_header(sess: dict[str, Any], style: Style) -> None:
    print(style.bold(sess['session_key']))
    meta_parts = [
        f"harness={sess['harness']}",
        f"host={sess['host']}",
        f"project={sess['project_name'] or '-'}",
        f"model={sess['model'] or '-'}",
    ]
    if sess.get('agent_role'):
        meta_parts.append(f"role={sess['agent_role']}")
    print('  ' + ' | '.join(meta_parts))
    if sess.get('title'):
        print(f"  title:   {sess['title']}")
    if sess.get('cwd'):
        print(f"  cwd:     {sess['cwd']}")
    print(
        f"  time:    {fmt_ts(sess['started_at'])} -> {fmt_ts(sess['ended_at'])} "
        f"({fmt_duration(sess['duration_ms'])})"
    )
    print(
        f"  counts:  turns={sess['turn_count']:,} (human={sess['human_message_count']:,}, "
        f"relay={sess['relay_message_count']:,}, auto={sess['automation_message_count']:,}) | "
        f"tools={sess['tool_call_count']:,} | thinking={sess['thinking_block_count']:,}"
    )
    cost_s = f" | cost=${sess['cost_usd']:.4f}" if sess.get('cost_usd') else ''
    print(
        f"  tokens:  in={sess['input_tokens']:,} out={sess['output_tokens']:,} "
        f"cache_r={sess['cache_read_tokens']:,} reas={sess['reasoning_tokens']:,}{cost_s}"
    )
    if sess.get('parent_session_key') or (sess.get('root_session_key') and sess['root_session_key'] != sess['session_key']):
        print(
            f"  lineage: parent={sess['parent_session_key'] or '-'} | "
            f"root={sess['root_session_key'] or '-'} (depth={sess['nesting_depth']})"
        )


# ---------------------------------------------------------------------------
# Subcommand: tree
# ---------------------------------------------------------------------------

def cmd_tree(args: argparse.Namespace, style: Style) -> int:
    lake = open_readonly(args.lake_db, 'session-lake')
    try:
        target_key = resolve_session_key(lake, args.session_key)

        # Walk up to true root via parent_session_key / root_session_key.
        cur_key = target_key
        seen_up = {cur_key}
        while True:
            row = lake.execute(
                'SELECT parent_session_key, fork_from_session_key, root_session_key FROM sessions WHERE session_key = ?',
                (cur_key,),
            ).fetchone()
            if not row:
                break
            nxt = row['parent_session_key'] or row['fork_from_session_key']
            if not nxt or nxt in seen_up:
                if row['root_session_key'] and row['root_session_key'] not in seen_up:
                    exists = lake.execute('SELECT 1 FROM sessions WHERE session_key = ?', (row['root_session_key'],)).fetchone()
                    if exists:
                        cur_key = row['root_session_key']
                break
            exists = lake.execute('SELECT 1 FROM sessions WHERE session_key = ?', (nxt,)).fetchone()
            if not exists:
                break
            seen_up.add(nxt)
            cur_key = nxt
        root_key = cur_key

        # Gather all sessions belonging to this root_session_key or connected via parent/session_links.
        nodes: dict[str, dict[str, Any]] = {}
        queue = [root_key, target_key]
        visited: set[str] = set()
        edges: dict[str, list[tuple[str, str]]] = defaultdict(list)  # parent -> [(child, relation)]
        edge_set: set[tuple[str, str, str]] = set()

        # First pull everything with matching root_session_key.
        for r in lake.execute(
            """
            SELECT session_key, harness, host, project_name, agent_role, title,
                   parent_session_key, fork_from_session_key, root_session_key, nesting_depth,
                   started_at, duration_ms, turn_count, tool_call_count, thinking_block_count
            FROM sessions
            WHERE root_session_key = ? OR session_key = ?
            """,
            (root_key, root_key),
        ):
            d = dict(r)
            nodes[d['session_key']] = d
            queue.append(d['session_key'])

        # Expand via session_links & parent/fork references.
        while queue:
            k = queue.pop(0)
            if k in visited:
                continue
            visited.add(k)
            if k not in nodes:
                r = lake.execute(
                    """
                    SELECT session_key, harness, host, project_name, agent_role, title,
                           parent_session_key, fork_from_session_key, root_session_key, nesting_depth,
                           started_at, duration_ms, turn_count, tool_call_count, thinking_block_count
                    FROM sessions WHERE session_key = ?
                    """,
                    (k,),
                ).fetchone()
                if r:
                    nodes[k] = dict(r)

            for r in lake.execute(
                'SELECT parent_session_key, child_session_key, relation FROM session_links '
                'WHERE parent_session_key = ? OR child_session_key = ?',
                (k, k),
            ):
                p, c, rel = r['parent_session_key'], r['child_session_key'], r['relation']
                if (p, c, rel) not in edge_set:
                    edge_set.add((p, c, rel))
                    edges[p].append((c, rel))
                if p not in visited:
                    queue.append(p)
                if c not in visited:
                    queue.append(c)

            for r in lake.execute(
                'SELECT session_key FROM sessions WHERE parent_session_key = ? OR fork_from_session_key = ?',
                (k, k),
            ):
                ck = r['session_key']
                if ck not in visited:
                    queue.append(ck)

        # Ensure parent_session_key / fork_from_session_key edges are represented even if not in session_links.
        for sk, d in list(nodes.items()):
            p = d.get('parent_session_key')
            f = d.get('fork_from_session_key')
            if p and p != sk and not any(x[0] == p and x[1] == sk for x in edge_set):
                edge_set.add((p, sk, 'subagent'))
                edges[p].append((sk, 'subagent'))
            if f and f != sk and not any(x[0] == f and x[1] == sk for x in edge_set):
                edge_set.add((f, sk, 'fork'))
                edges[f].append((sk, 'fork'))

        # Deduplicate child edges per parent and sort chronologically.
        children_map: dict[str, list[tuple[str, str]]] = {}
        child_keys: set[str] = set()
        for p, lst in edges.items():
            seen_c: dict[str, str] = {}
            for c, rel in lst:
                if c not in seen_c:
                    seen_c[c] = rel
            ordered = sorted(
                seen_c.items(),
                key=lambda item: ((nodes.get(item[0], {}).get('started_at') or ''), item[0]),
            )
            children_map[p] = ordered
            for c, _ in ordered:
                child_keys.add(c)

        # Determine display roots.
        top_roots = [k for k in nodes if k not in child_keys]
        if root_key in top_roots:
            top_roots.remove(root_key)
            top_roots.insert(0, root_key)
        elif not top_roots:
            top_roots = [root_key]

        if args.json:
            def build_json_node(sk: str, rel: str | None, seen: set[str]) -> dict[str, Any]:
                info = nodes.get(sk, {'session_key': sk, 'missing': True})
                out = dict(info)
                if rel:
                    out['relation'] = rel
                out['is_target'] = (sk == target_key)
                if sk in seen:
                    out['cycle_ref'] = True
                    out['children'] = []
                    return out
                nxt_seen = seen | {sk}
                out['children'] = [build_json_node(c, crel, nxt_seen) for c, crel in children_map.get(sk, [])]
                return out

            print(json.dumps({
                'target_session_key': target_key,
                'root_session_key': root_key,
                'total_nodes': len(nodes),
                'trees': [build_json_node(rk, None, set()) for rk in top_roots],
            }, indent=2))
            return 0

        print(style.dim(f'Session tree for {target_key} ({len(nodes)} session(s)):\n'))

        def render(sk: str, rel: str | None, prefix: str, is_last: bool, is_root: bool, seen: set[str]) -> None:
            branch = '' if is_root else ('└── ' if is_last else '├── ')
            info = nodes.get(sk)
            marker = style.yellow(' ◀ TARGET') if sk == target_key else ''
            rel_tag = f'[{rel}] ' if rel else ''

            if info is None:
                print(f'{prefix}{branch}{style.dim(rel_tag)}{style.dim(sk)} (external/missing){marker}')
                return

            key_str = style.bold(style.cyan(sk)) if sk == target_key else style.cyan(sk)
            role_s = f" role={style.magenta(info['agent_role'])}" if info.get('agent_role') else ''
            proj_s = f" proj={info['project_name']}" if info.get('project_name') else ''
            stats_s = (
                f"turns={info['turn_count']} tools={info['tool_call_count']} "
                f"think={info['thinking_block_count']} {fmt_duration(info['duration_ms'])} "
                f"{fmt_ts(info['started_at'])}"
            )
            title_s = ''
            if info.get('title'):
                t_clean = re.sub(r'\s+', ' ', info['title']).strip()
                if len(t_clean) > 70:
                    t_clean = t_clean[:67] + '...'
                title_s = f' "{t_clean}"'

            print(f'{prefix}{branch}{style.dim(rel_tag)}{key_str}{role_s}{proj_s} {style.dim(stats_s)}{title_s}{marker}')
            if sk in seen:
                return
            kids = children_map.get(sk, [])
            next_prefix = prefix + ('' if is_root else ('    ' if is_last else '│   '))
            for i, (ck, crel) in enumerate(kids):
                render(ck, crel, next_prefix, i == len(kids) - 1, False, seen | {sk})

        for idx, rk in enumerate(top_roots):
            render(rk, None, '', idx == len(top_roots) - 1, True, set())
        return 0
    finally:
        lake.close()


# ---------------------------------------------------------------------------
# Subcommand: artifacts
# ---------------------------------------------------------------------------

def cmd_artifacts(args: argparse.Namespace, style: Style) -> int:
    if args.show is not None:
        lake = open_readonly(args.lake_db, 'session-lake')
        try:
            row = lake.execute('SELECT * FROM harness_artifacts WHERE artifact_id = ?', (args.show,)).fetchone()
            if not row:
                raise SystemExit(f'Error: artifact #{args.show} not found')
            d = dict(row)
            if args.json:
                print(json.dumps(d, indent=2))
                return 0
            print(style.bold(f"artifact#{d['artifact_id']} {d['name']}"))
            print(
                f"  harness={d['harness']} | host={d['host']} | kind={d['artifact_kind']} | "
                f"size={fmt_bytes(d['byte_size'])} | updated={fmt_ts(d['updated_at'])}"
            )
            if d.get('relative_path'):
                print(f"  path:    {d['relative_path']}")
            if d.get('session_key'):
                print(f"  session: {d['session_key']}")
            print('\n' + (d.get('content_text') or ''))
            return 0
        finally:
            lake.close()

    if args.query:
        t0 = time.monotonic()
        fts = open_readonly(args.fts_db, 'FTS5 search index')
        try:
            results = search_artifacts(
                fts,
                args.query,
                lake_db=args.lake_db,
                project=None,
                harness=args.harness,
                artifact_kind=args.kind,
                limit=args.limit,
                include_preview=False,
                mode=getattr(args, 'mode', 'auto'),
            )
        finally:
            fts.close()

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if args.json:
            clean = [
                {**r, 'snippet': clean_snippet_json(r['snippet'])}
                for r in results
            ]
            print(json.dumps({
                'query': args.query,
                'elapsed_ms': round(elapsed_ms, 2),
                'count': len(clean),
                'results': clean,
            }, indent=2))
            return 0

        if not results:
            print(f'No artifacts matching {args.query!r} ({elapsed_ms:.1f}ms).')
            return 0

        print(style.dim(f'{len(results)} artifact(s) matching {args.query!r} in {elapsed_ms:.1f}ms\n'))
        for idx, r in enumerate(results, 1):
            bm25_tag = f"bm25={r['bm25_score']:.2f}"
            print(
                f"{style.bold(f'{idx}.')} artifact#{r['artifact_id']} {style.yellow(r['name'])} "
                f"[{style.green(r['harness'])}/{r['host']} | {r['artifact_kind']}] "
                f"{style.dim(bm25_tag)}"
            )
            if r.get('relative_path'):
                print('   ' + style.dim(r['relative_path']))
            if r.get('session_key'):
                print('   ' + style.cyan(r['session_key']))
            print('   ' + style.highlight_snippet(r['snippet']))
            print()
        return 0

    # Browse/list mode without query.
    lake = open_readonly(args.lake_db, 'session-lake')
    try:
        where = []
        params: list[Any] = []
        if args.harness:
            where.append('LOWER(harness) = LOWER(?)')
            params.append(args.harness)
        if args.kind:
            where.append('LOWER(artifact_kind) = LOWER(?)')
            params.append(args.kind)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ''
        params.append(args.limit)

        rows = lake.execute(
            f"""
            SELECT artifact_id, harness, host, artifact_kind, name, relative_path,
                   project_name, session_key, byte_size, updated_at
            FROM harness_artifacts
            {where_sql}
            ORDER BY COALESCE(updated_at, '') DESC, artifact_id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        if args.json:
            print(json.dumps([dict(r) for r in rows], indent=2))
            return 0

        if not rows:
            print('No artifacts found.')
            return 0

        headers = ['ID', 'Harness', 'Kind', 'Name', 'Size', 'Updated', 'Session / Path']
        table_rows = []
        for r in rows:
            loc = r['session_key'] or r['relative_path'] or '-'
            if len(loc) > 55:
                loc = '...' + loc[-52:]
            name = r['name']
            if len(name) > 36:
                name = name[:33] + '...'
            table_rows.append([
                str(r['artifact_id']),
                r['harness'],
                r['artifact_kind'],
                name,
                fmt_bytes(r['byte_size']),
                fmt_ts(r['updated_at']),
                loc,
            ])
        print_table(headers, table_rows, right_align={0, 4})
        return 0
    finally:
        lake.close()


# ---------------------------------------------------------------------------
# Argument parser & main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    root_common = argparse.ArgumentParser(add_help=False)
    root_common.add_argument(
        '--lake-db',
        type=Path,
        default=DEFAULT_LAKE_DB,
        help=f'Path to session-lake.sqlite (default: {DEFAULT_LAKE_DB})',
    )
    root_common.add_argument(
        '--fts-db',
        type=Path,
        default=DEFAULT_FTS_DB,
        help=f'Path to session-lake-fts.sqlite (default: {DEFAULT_FTS_DB})',
    )
    root_common.add_argument('--no-color', action='store_true', default=False, help='Disable ANSI color output')

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--lake-db', type=Path, default=argparse.SUPPRESS, help='Path to session-lake.sqlite')
    common.add_argument('--fts-db', type=Path, default=argparse.SUPPRESS, help='Path to session-lake-fts.sqlite')
    common.add_argument('--no-color', action='store_true', default=argparse.SUPPRESS, help='Disable ANSI color output')

    parser = argparse.ArgumentParser(
        prog='lake',
        description='Search archived agent conversations and inspect individual sessions (read-only).',
        epilog='Other commands: lake sync --help, lake workload --help, lake bench --help.',
        parents=[root_common],
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # lake projects
    p_proj = sub.add_parser('projects', parents=[common], help='List projects in the session lake')
    p_proj.add_argument('--limit', type=int, default=30, help='Max projects to display (default: 30)')
    p_proj.add_argument('--harness', help='Filter by harness (claude, codex, opencode, antigravity, orchestra, cursor)')
    p_proj.add_argument('--json', action='store_true', help='Output JSON')
    p_proj.set_defaults(func=cmd_projects)

    # lake search
    p_search = sub.add_parser('search', parents=[common], help='Full-text search across blocks, tools, errors, and artifacts')
    p_search.add_argument('query', nargs='+', help='Search query (supports FTS5 phrases, AND/OR/NOT, prefix*)')
    p_search.add_argument(
        '--scope',
        choices=('blocks', 'tools', 'errors', 'artifacts', 'all'),
        default='blocks',
        help='Search scope (default: blocks)',
    )
    p_search.add_argument('--project', help='Filter by project_name (case-insensitive, supports * wildcard)')
    p_search.add_argument('--harness', help='Filter by harness')
    p_search.add_argument(
        '--origin',
        choices=('human', 'agent', 'relay', 'automation', 'tool', 'unknown'),
        help='Filter block turns by origin_kind',
    )
    p_search.add_argument(
        '--kind',
        choices=('text', 'thinking', 'thinking_summary', 'tool_result'),
        help='Filter blocks by block_kind',
    )
    p_search.add_argument(
        '--mode',
        choices=SEARCH_MODES,
        default='auto',
        help='Lexical matching mode: auto (STRICT -> fast RELAXED fallback), strict (implicit AND), relaxed (fast selective OR) (default: auto)',
    )
    p_search.add_argument('--limit', type=int, default=15, help='Max results to return (default: 15)')
    p_search.add_argument('--json', action='store_true', help='Output JSON')
    p_search.add_argument(
        '--rerank',
        action='store_true',
        help=f'Shorthand for local llama-swap reranking ({DEFAULT_LLAMA_SWAP_RERANK_URL}, model={DEFAULT_RERANK_MODEL})',
    )
    p_search.add_argument(
        '--abstain',
        action='store_true',
        help='Apply calibrated decoy-abstention threshold for the active reranker (implies --rerank)',
    )
    p_search.add_argument(
        '--min-score',
        type=float,
        default=None,
        help='Minimum rerank score cutoff; results below this threshold are filtered out (implies --rerank)',
    )
    p_search.add_argument(
        '--no-strict-guard',
        action='store_true',
        help='Disable exact-lexical STRICT RRF protection during reranking',
    )
    p_search.add_argument('--rerank-url', help='Optional HTTP reranker endpoint (/v1/rerank or /rerank)')
    p_search.add_argument('--rerank-model', help='Optional reranker model name')
    p_search.add_argument('--rerank-top', type=int, default=50, help='BM25 candidates sent to reranker (default: 50)')
    p_search.add_argument(
        '--rerank-max-chars',
        type=int,
        default=int(os.environ.get('SESSION_LAKE_RERANK_MAX_CHARS', str(DEFAULT_RERANK_MAX_CHARS))),
        help=f'Max chars per match-centered document sent to reranker (default: {DEFAULT_RERANK_MAX_CHARS})',
    )
    p_search.set_defaults(func=cmd_search)

    # lake show
    p_show = sub.add_parser('show', parents=[common], help='Inspect a session transcript or its tool invocations')
    p_show.add_argument('session_key', help='Full session_key, native_id, or unique substring')
    p_show.add_argument('--turns', help='Turn sequence filter: A:B (inclusive), A:, :B, or N')
    p_show.add_argument('--thinking', action='store_true', help='Expand visible thinking / thinking_summary blocks')
    p_show.add_argument('--tools-only', action='store_true', help='Show only tool_invocations for this session')
    p_show.add_argument('--max-chars', type=int, default=4000, help='Max chars per block in text mode (0 = unlimited)')
    p_show.add_argument('--json', action='store_true', help='Output JSON')
    p_show.set_defaults(func=cmd_show)

    # lake tree
    p_tree = sub.add_parser('tree', parents=[common], help='Show root/parent/children ancestry tree for a session')
    p_tree.add_argument('session_key', help='Full session_key, native_id, or unique substring')
    p_tree.add_argument('--json', action='store_true', help='Output JSON')
    p_tree.set_defaults(func=cmd_tree)

    # lake artifacts
    p_art = sub.add_parser('artifacts', parents=[common], help='List, search, or display harness-owned artifacts')
    p_art.add_argument('--harness', help='Filter by harness')
    p_art.add_argument('--kind', help='Filter by artifact_kind (memory, plan, brief, workflow_summary, instruction, goal, brain_artifact)')
    p_art.add_argument('--query', help='Full-text search query over artifacts')
    p_art.add_argument(
        '--mode',
        choices=SEARCH_MODES,
        default='auto',
        help='Lexical matching mode for --query (default: auto)',
    )
    p_art.add_argument('--limit', type=int, default=20, help='Max artifacts to display (default: 20)')
    p_art.add_argument('--show', type=int, metavar='ID', help='Display full content of a specific artifact_id')
    p_art.add_argument('--json', action='store_true', help='Output JSON')
    p_art.set_defaults(func=cmd_artifacts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    use_color = sys.stdout.isatty() and not args.no_color and not os.environ.get('NO_COLOR')
    style = Style(use_color)
    return int(args.func(args, style))


if __name__ == '__main__':
    raise SystemExit(main())
