#!/usr/bin/env python3
"""Deterministic Project Dossier Builder for session-lake.sqlite (Extraction Spec v2.1).

Opens session-lake.sqlite (and optionally session-lake-fts.sqlite) strictly read-only
(`mode=ro`, `PRAGMA query_only=ON`), runs CPU-only deterministic SQL/Python aggregations,
and emits a self-contained dossier directory:

  - manifest.json             Pinned provenance, counts, date range, tokens & list-price USD
  - 01-human-timeline.md      Chronological log of all origin_kind='human' turns + census
  - 02-artifacts-and-rules.md Harness artifacts + rule/cap/stop/method-change trace (Rule 4)
  - 03-costs-and-spends.md    Deterministic list-price cost & token tables by phase/week/host/model
  - 04-errors-and-tools.md    Canonical tool rollup, top recurring failure signatures, stall clusters
  - 05-steering-windows.md    High-signal human steering moments with both-sides context (Rule 5)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

from paths import REPO_ROOT, default_fts_db, default_lake_db

DEFAULT_LAKE_DB = default_lake_db()
DEFAULT_FTS_DB = default_fts_db()
DEFAULT_DOSSIERS_ROOT = REPO_ROOT / 'dossiers'

# ---------------------------------------------------------------------------
# Explicit List-Price Table (USD per 1,000,000 tokens)
# Tuple: (input, output, cache_read, cache_write)
# List-price estimates as of Dec 11, 2026; these are not recorded charges.
# ---------------------------------------------------------------------------
LIST_PRICES_PER_1M: dict[str, tuple[float, float, float, float]] = {
    # Anthropic Claude
    'claude-fable-5-2': (8.0, 40.0, 0.20, 10.0),
    'claude-mythos-5-2': (8.0, 40.0, 0.20, 10.0),
    'claude-fable-5-1': (10.0, 50.0, 0.25, 12.5),
    'claude-mythos-5-1': (10.0, 50.0, 0.25, 12.5),
    'claude-fable-5': (10.0, 50.0, 1.00, 12.5),
    'claude-opus-5-5': (4.0, 20.0, 0.20, 5.0),
    'claude-opus-5': (5.0, 25.0, 0.50, 6.25),
    'claude-opus-4-8': (5.0, 25.0, 0.50, 6.25),
    'claude-opus-4-7': (5.0, 25.0, 0.50, 6.25),
    'claude-opus-4-6': (5.0, 25.0, 0.50, 6.25),
    'claude-opus-4-5': (5.0, 25.0, 0.50, 6.25),
    'claude-opus-4-1': (15.0, 75.0, 1.50, 18.75),
    'claude-opus-4': (15.0, 75.0, 1.50, 18.75),
    'claude-sonnet-5-5': (2.0, 10.0, 0.10, 2.5),
    'claude-sonnet-5': (2.0, 10.0, 0.20, 2.5),
    'claude-sonnet-4-6': (3.0, 15.0, 0.30, 3.75),
    'claude-sonnet-4-5': (3.0, 15.0, 0.30, 3.75),
    'claude-sonnet-4': (3.0, 15.0, 0.30, 3.75),
    'claude-haiku-5-5': (0.10, 0.50, 0.01, 0.125),
    'claude-haiku-4-5': (1.0, 5.0, 0.10, 1.25),
    # OpenAI GPT / Codex
    'gpt-6.1-sol': (2.0, 10.0, 0.10, 2.5),
    'gpt-6-sol': (2.0, 10.0, 0.20, 2.5),
    'gpt-6-astra': (10.0, 50.0, 1.00, 12.5),
    'gpt-6-luna': (0.10, 0.50, 0.01, 0.125),
    'gpt-5.6-sol': (4.0, 20.0, 0.40, 5.0),
    'gpt-5.6-terra': (2.0, 12.0, 0.20, 2.5),
    'gpt-5.6-luna': (0.20, 1.20, 0.02, 0.25),
    'gpt-5.6': (4.0, 20.0, 0.40, 5.0),
    'gpt-5.5-pro': (30.0, 180.0, 3.00, 30.0),
    'gpt-5.5': (5.0, 30.0, 0.50, 5.0),
    'gpt-5.4-mini': (0.75, 4.50, 0.075, 0.75),
    'gpt-5.4-nano': (0.20, 1.25, 0.02, 0.20),
    'gpt-5.4': (2.5, 15.0, 0.25, 2.5),
    'gpt-5.3-codex-spark': (1.75, 14.0, 0.175, 1.75),
    'gpt-5.3-codex': (1.75, 14.0, 0.175, 1.75),
    'gpt-5.2': (1.75, 14.0, 0.175, 1.75),
    'gpt-5.1': (1.25, 10.0, 0.125, 1.25),
    'gpt-5-mini': (0.25, 2.0, 0.025, 0.25),
    'gpt-5': (1.25, 10.0, 0.125, 1.25),
    'gpt-4.1': (2.0, 8.0, 0.50, 2.0),
    'gpt-4o': (2.5, 10.0, 1.25, 2.5),
    'o3': (2.0, 8.0, 0.50, 2.0),
    'o4-mini': (1.1, 4.4, 0.275, 1.1),
    # DeepSeek
    'deepseek-flash': (0.15, 0.60, 0.003, 0.15),
    'deepseek-v4-flash': (0.15, 0.60, 0.003, 0.15),
    'deepseek-v4-pro': (0.66, 1.98, 0.022, 0.66),
    # xAI Grok
    'grok-4.7': (2.0, 6.0, 0.50, 2.0),
    'grok-4.6': (2.0, 6.0, 0.50, 2.0),
    'grok-4.5': (2.0, 6.0, 0.30, 2.0),
    'grok-4.3': (1.25, 2.50, 0.20, 1.25),
    # Google Gemini
    'gemini-3.8-flash': (0.75, 3.75, 0.075, 0.75),
    'gemini-3.7-flash': (0.75, 3.75, 0.075, 0.75),
    'gemini-3.6-flash': (0.75, 3.75, 0.075, 0.75),
    'gemini-3.5-flash': (1.50, 9.00, 0.15, 1.50),
    'gemini-3.1-pro': (2.0, 12.0, 0.20, 2.0),
    'gemini-3.1-pro-preview': (2.0, 12.0, 0.20, 2.0),
    'gemini-3-flash-preview': (0.50, 3.00, 0.05, 0.50),
    'gemini-2.5-pro': (1.25, 10.0, 0.125, 1.25),
    'gemini-2.5-flash': (0.30, 2.50, 0.03, 0.30),
    # GLM / Kimi / Qwen
    'glm-5.3': (1.40, 4.40, 0.26, 0.0),
    'glm-5.2': (1.40, 4.40, 0.26, 0.0),
    'glm-5.1': (1.40, 4.40, 0.26, 0.0),
    'glm-5': (1.00, 3.20, 0.20, 0.0),
    'kimi-k3': (3.00, 15.0, 0.30, 3.0),
    'kimi-k2.7-code': (0.95, 4.00, 0.19, 0.95),
}

# Models absent from the catalog, priced by explicit analogy and marked as estimates (Spec v2.1 Rule 12).
ESTIMATE_PRICE_ALIASES: dict[str, str] = {
    'gpt-6.3-astra': 'gpt-6-astra',
    'gpt-6.3-sol': 'gpt-6.1-sol',
    'gpt-6.2-astra': 'gpt-6-astra',
    'gpt-6.2-sol': 'gpt-6.1-sol',
    'gpt-6-astra-ultrafast': 'gpt-6-astra',
    'gpt-6.1-terra': 'gpt-5.6-terra',
    'gemini-4-argon': 'gemini-3.1-pro',
    'gemini-4-neon': 'gemini-3.1-pro',
    'codex-auto-review': 'gpt-6.1-sol',
}

# Harnesses where reasoning_tokens is stored separately from output_tokens and must be added for billing.
SEPARATE_REASONING_HARNESSES = frozenset({'opencode', 'orchestra'})


def open_ro(db_path: Path) -> sqlite3.Connection:
    """Open SQLite database strictly read-only."""
    if not db_path.exists():
        raise FileNotFoundError(f'Database not found: {db_path}')
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA query_only = ON')
    con.execute('PRAGMA temp_store = MEMORY')
    return con


def normalize_model(raw: str | None) -> tuple[str, str]:
    """Return (normalized_model_id, provider_id_if_known)."""
    if not raw:
        return ('unknown', '')
    s = raw.strip()
    provider = ''
    if s.startswith('{'):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                provider = str(obj.get('providerID') or obj.get('provider') or '').strip().lower()
                s = str(obj.get('id') or obj.get('model') or s)
        except ValueError:
            pass
    s_low = s.strip().lower()
    if '/' in s_low:
        prov_part, model_part = s_low.rsplit('/', 1)
        if not provider:
            provider = prov_part
        s_low = model_part
    s_low = re.sub(r'\[[^\]]*\]$', '', s_low).strip()
    s_low = re.sub(r'-(high|medium|low|max|default|minimal|xhigh)$', '', s_low).strip()
    return (s_low or 'unknown', provider)


def resolve_model_price(raw_model: str | None) -> tuple[str, tuple[float, float, float, float] | None, bool, str]:
    """Return (norm_model, price_tuple_or_None, is_estimate, basis_note)."""
    nm, _prov = normalize_model(raw_model)
    if not nm or nm in ('unknown', '<synthetic>'):
        return (nm, None, False, 'unpriced')
    if nm in LIST_PRICES_PER_1M:
        return (nm, LIST_PRICES_PER_1M[nm], False, nm)
    if nm in ESTIMATE_PRICE_ALIASES:
        ref = ESTIMATE_PRICE_ALIASES[nm]
        return (nm, LIST_PRICES_PER_1M[ref], True, f'est:{ref}')
    # Longest prefix match in exact table
    best_exact = max((k for k in LIST_PRICES_PER_1M if nm.startswith(k)), key=len, default=None)
    if best_exact:
        return (nm, LIST_PRICES_PER_1M[best_exact], True, f'prefix:{best_exact}')
    best_est = max((k for k in ESTIMATE_PRICE_ALIASES if nm.startswith(k)), key=len, default=None)
    if best_est:
        ref = ESTIMATE_PRICE_ALIASES[best_est]
        return (nm, LIST_PRICES_PER_1M[ref], True, f'est-prefix:{ref}')
    return (nm, None, False, 'unpriced')


def calc_turn_cost(
    harness: str,
    model_raw: str | None,
    input_tokens: int,
    output_tokens: int,
    cache_read: int,
    cache_write: int,
    reasoning_tokens: int,
    recorded_cost: float | None,
) -> tuple[float, bool, str, int]:
    """Return (usd_cost, is_estimate, norm_model, billed_output_tokens)."""
    billed_out = output_tokens + (reasoning_tokens if harness in SEPARATE_REASONING_HARNESSES else 0)
    nm, price, is_est, _basis = resolve_model_price(model_raw)
    if price is not None:
        p_in, p_out, p_cr, p_cw = price
        usd = (
            input_tokens * p_in
            + billed_out * p_out
            + cache_read * p_cr
            + cache_write * p_cw
        ) / 1_000_000.0
        return (usd, is_est, nm, billed_out)
    if recorded_cost and recorded_cost > 0:
        return (float(recorded_cost), True, nm, billed_out)
    return (0.0, False, nm, billed_out)


# ---------------------------------------------------------------------------
# Human message sub-classification (without ever altering DB origin_kind)
# Separates genuine user-typed text from injected wrappers / delegated briefs
# stored under origin_kind='human'.
# ---------------------------------------------------------------------------
INJECTED_PREFIXES = (
    '<conversation_history>',
    '<conversation-checkpoint>',
    '<environment_context',
    '<codex_internal_context',
    'You are the Chief, refreshed IN PLACE',
    'Docket recurring fired.',
    'Reply from another agent to your a2a_send',
    '<openchamber-session',
    '<background-result',
    '<agent-message',
    'This session is being continued',
    'FROM FACTORY (worker settle notice)',
    'When the user gives you an issue or a change under review',
)

DELEGATED_BRIEF_RE = re.compile(
    r'^(?:\[chief\]|\[worker\]|From the chief of staff:|Lead:|DISPOSITION\b|'
    r'REFERENCE clarification|Goal:\s*milestone|Formats lane active|Emulator lane|'
    r'Analysis lane:|ROM IMPORT COMPLETE|30-minute emulator checkpoint|'
    r'Continue [A-Z][a-z]+:|[\w.-]+:\s*(?:the supplied|route picked|milestone|both Astra|after a bounded)|'
    r'[\w.-]+ lead ses_|Lean-setup owner coordination:|'
    r'DS-[A-Z0-9-]+|SAME authorized|AUTHORIZED RESUME|Fresh sole |'
    r'Small\s+(?:factual|ORIGINAL|Motion)|Late surge lane|'
    r'PASS\s+main|FINAL\s+exact|Writeowned\b|'
    r'#\s*[0-9A-F]{5,8}\s*[—-]|Read-only inventory complete)',
    re.I,
)

A2A_DISPATCH_BODY_RE = re.compile(
    r'(?:<=\s*\d+\s*min\b|<=\s*\d+\s*lines\b|No\s+source/tests|Runway\s+(?:refused|shared)|'
    r'MANUAL\s*DISJOINT|Report\s+lead/2026-|stay\s+project\s+(?:nested|folder)|'
    r'Own\s+ONLY\s+relevant|no\s+otherdocs/LEAD)',
    re.I,
)

# Census classification rules (Spec v2.1 Rule 2)
CENSUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ('stop', re.compile(r'\b(full stop|stop\b|park\b|halt|cancel|abandon|kill\b|shut down|pause\b)', re.I)),
    ('throttle', re.compile(r'\b(slow\b.*\bdown|slow down|throttle|cap\b|budget|credits?\s*(?:per\s*day|limit|running out)|burn(?:ing)?|too fast|scale back|switch back to sol)', re.I)),
    ('push', re.compile(r'\b(go to it|scale up|grind on|push\b|wider|faster|more workers|how come we aren.?t moving|aren.?t moving|move faster|let .* grind|make it so)', re.I)),
    ('status_question', re.compile(r'\b(stuck again|still running|where is .* at|how is .* going|status\b|stalled out|any update|haven.?t seen|are we stuck|what happened|is .* still)\b|\?$', re.I)),
    ('method_change', re.compile(r'\b(rework|strategy|static|instead of|don.?t play|play sessions|save[d]? state|oracle|standing order|switch to|move .* to claude|completely rework|rebuild)', re.I)),
    ('complaint', re.compile(r'\b(fucking|nothing|ton of token|massive failure|off the rails|highest tax|wasted|garbage|broken|wrong|useless|still broken|why did)', re.I)),
    ('audit_request', re.compile(r'\b(audit|review|check|verify|inspect|compare|retro|postmortem|case study|evidence)', re.I)),
    ('settings_change', re.compile(r'\b(/model|/effort|opus|sonnet|astra|sol|fable|grok|gemini|claude|codex)\b', re.I)),
    ('approval', re.compile(r'^(yes|yeah|yep|ok|okay|sure|sounds good|go ahead|approved|confirm|do it|fine|lgtm)\b', re.I)),
    ('unblock', re.compile(r'\b(download|completed|bios|rom|iso|url|https?://|here pull|in downloads|installed|credential|permission)', re.I)),
]

# High-signal steering detector for 05-steering-windows.md
STEERING_SIGNALS: list[tuple[str, int, re.Pattern[str]]] = [
    ('stop_or_park', 5, re.compile(r'\b(full stop|park\s+\w+|should park|abandon|halt|stop\s+all|complete(?:ly)?\s+stop|before .* does any more)\b', re.I)),
    ('cap_or_throttle', 5, re.compile(r'\b(slow .* down|slow down|daily cap|credits? per day|credit budget|throttle|burn(?:ing)?|switch back to sol|running out|credits?)\b', re.I)),
    ('method_or_rule', 4, re.compile(r'\b(rework|strategy|standing order|static analysis|static rebuild|instead of|saved? state|make it so|you do the playing|play sessions|highest tax)\b', re.I)),
    ('push_or_scale', 4, re.compile(r'\b(arent moving|aren.?t moving|grind on opus|scale up|go to it|let .* grind)\b', re.I)),
    ('correction_or_frustration', 4, re.compile(r'\b(ton of token|basically .* nothing|massive failure|off the rails|wrong|don.?t|actually,|wait\b|cancel|no,\s|not what i)\b', re.I)),
    ('stall_alarm', 3, re.compile(r'\b(stuck again|stalled out|still running|where is .* at|how is .* going|nothing is stuck)\b', re.I)),
    ('unblock_or_oracle', 2, re.compile(r'\b(here pull|download .* completed|oracle|pcsx2|ida-skill|ghidra|bios)\b', re.I)),
]

# Rule/cap/stop/governance trace patterns for 02-artifacts-and-rules.md (Spec v2.1 Rule 4)
RULE_TRACE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ('daily_cap_or_budget', re.compile(r'\b(1,?500\s+credits|credits?\s+per\s+day|daily\s+cap|credit\s+budget|spend[- ]without[- ]progress|slow the \w+ stuff down)\b', re.I)),
    ('strategy_or_method_rule', re.compile(r"\b(changed\s+\w+'?s\s+strategy|test answer key|only now and then|you do the playing|occasional integration checks|half-day rule|no ps2 reference|static analysis|rework its strategy|standing order)\b", re.I)),
    ('stop_or_park_rule', re.compile(r'\b(full stop|park\s+\w+|parked\s+projects|warnings only|before \w+ does ANY more play)\b', re.I)),
    ('provider_or_safety_block', re.compile(r'\b(refused|safety\s+stop|provider\s+block|blocked\s+by\s+provider|standing order.*safety|safety things|content\s+policy|policy\s+block)\b', re.I)),
    ('restart_or_handoff', re.compile(r'\b(refreshed IN PLACE|system-redesign|restart\s+dropped|dropped the cap|lost at .* restart)\b', re.I)),
]

# Spec / lead doc revision & overclaim / supersession trail (generic across projects)
SPEC_REVISION_RE = re.compile(
    r'(?:CHARACTER\.md|LEAD\.md|PROJECT\.md|GAPS\.md|SPEC\.md|REPORT\.md)'
    r'[\s\S]{0,600}?'
    r'(?:superseded|Cancel binding|Cancel order|0x49F0C0|0x5043A0|Handed to:|'
    r'Manual navigation|maintenance frontend|ROOT released|ROOT integration released|'
    r'Second static gate rejected|UNKNOWN|PARTIAL)',
    re.I,
)


def classify_human_turn(
    text: str,
    is_child_session: bool,
    session_title: str | None,
    seq: int,
    scope: str,
) -> str:
    """Classify an origin_kind='human' turn into direct_typed, delegated_brief, or injected_wrapper."""
    s = (text or '').lstrip()
    if not s:
        return 'injected_wrapper'
    for pfx in INJECTED_PREFIXES:
        if s.startswith(pfx):
            return 'injected_wrapper'
    if is_child_session:
        return 'delegated_brief'
    title_l = (session_title or '').lower()
    if title_l.startswith('[worker]') or title_l.startswith('[cos]') or title_l.startswith('[ds]'):
        return 'delegated_brief'
    if DELEGATED_BRIEF_RE.match(s):
        return 'delegated_brief'
    if s.startswith('FACTORY PACK for ') or s.startswith('You are the lead of '):
        return 'delegated_brief'
    if scope == 'project' and len(s) > 220 and A2A_DISPATCH_BODY_RE.search(s[:900]):
        return 'delegated_brief'
    if scope == 'chief' and len(s) > 3500 and ('<conversation' in s[:500] or 'rotation key' in s[:300]):
        return 'injected_wrapper'
    return 'direct_typed'


def extract_clean_user_text(text: str) -> str:
    """Apply Spec v2.1 Rule 1 cleanup for display without modifying raw ground truth."""
    s = text or ''
    marker = '## My request:'
    idx = s.find(marker)
    if idx != -1 and idx < 2000:
        s = s[idx + len(marker):].lstrip()
    return s.strip()


def census_types_for(text: str) -> list[str]:
    clean = extract_clean_user_text(text)
    matched: list[str] = []
    for label, pat in CENSUS_PATTERNS:
        if pat.search(clean):
            matched.append(label)
    return matched or ['other']


def iso_week(ts: str | None) -> str:
    if not ts or len(ts) < 10:
        return 'unknown'
    try:
        d = datetime.fromisoformat(ts[:10])
        yr, wk, _ = d.isocalendar()
        return f'{yr}-W{wk:02d}'
    except ValueError:
        return 'unknown'


def fmt_ts(ts: str | None) -> str:
    if not ts:
        return 'unknown'
    return ts[:19].replace('T', ' ') + 'Z'


def fmt_usd(val: float) -> str:
    return f'${val:,.2f}'


def fmt_int(val: int) -> str:
    return f'{val:,}'


def clip(text: str | None, limit: int = 1200) -> str:
    if not text:
        return ''
    s = text.strip()
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + f' ... [+{len(s) - limit:,} chars]'


def one_line(text: str | None, limit: int = 200) -> str:
    if not text:
        return ''
    s = re.sub(r'\s+', ' ', text).strip()
    if len(s) <= limit:
        return s
    return s[:limit - 1].rstrip() + '…'


def md_escape_cell(text: str | None) -> str:
    if not text:
        return ''
    return re.sub(r'\s+', ' ', text).strip().replace('|', '\\|')


def normalize_error_sig(err: str | None, output: str | None, exit_code: int | None) -> str:
    raw = (err or '').strip()
    if not raw and output:
        # Pick the first non-empty error-looking line or first line
        lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
        for ln in lines:
            if re.search(r'(error|exception|failed|fatal|denied|not found|timeout|traceback|exit|refused|quota)', ln, re.I):
                raw = ln
                break
        if not raw and lines:
            raw = lines[0]
    if not raw:
        raw = f'exit_code={exit_code}' if exit_code is not None else 'unspecified_tool_error'
    # Strip volatile paths, hex addresses, UUIDs, timestamps, and numbers for clean clustering
    sig = raw.splitlines()[0].strip()[:220]
    sig = re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', '<uuid>', sig, flags=re.I)
    sig = re.sub(r'0x[0-9a-f]{4,}', '<hex>', sig, flags=re.I)
    sig = re.sub(r'\b[0-9a-f]{16,64}\b', '<hash>', sig, flags=re.I)
    sig = re.sub(r'/(?:Users|home|Volumes|tmp|var|run)/[^\s:\'"`]+', '<path>', sig)
    sig = re.sub(r'\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b', '<ts>', sig)
    sig = re.sub(r':\d+:\d+\b', ':<line>:<col>', sig)
    sig = re.sub(r'\bline \d+\b', 'line <n>', sig, flags=re.I)
    sig = re.sub(r'\s+', ' ', sig).strip()
    return sig[:160] or 'unspecified_tool_error'


def batched(items: list[Any], size: int = 400):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def fts_phrase(q: str) -> str:
    """Wrap a plain query string safely for FTS5 MATCH unless it already uses FTS syntax."""
    s = q.strip()
    if not s:
        return '""'
    if any(op in s for op in ('"', ' OR ', ' AND ', ' NOT ', ' NEAR ')):
        return s
    return '"' + s.replace('"', '""') + '"'


def fetch_turn_full_text(
    lake: sqlite3.Connection,
    turn_ids: list[int],
    include_thinking: bool = False,
) -> dict[int, str]:
    """Fetch concatenated text blocks for a set of turn_ids."""
    if not turn_ids:
        return {}
    kinds = ('text', 'tool_result', 'error', 'instruction', 'thinking', 'thinking_summary') if include_thinking else ('text', 'tool_result', 'error', 'instruction')
    k_ph = ','.join('?' * len(kinds))
    by_turn: dict[int, list[str]] = defaultdict(list)
    for chunk in batched(turn_ids, 400):
        ph = ','.join('?' * len(chunk))
        rows = lake.execute(
            f"""
            SELECT turn_id, kind, tool_name, text
            FROM blocks
            WHERE turn_id IN ({ph})
              AND text IS NOT NULL AND length(text) > 0
              AND kind IN ({k_ph})
            ORDER BY turn_id ASC, ordinal ASC
            """,
            (*chunk, *kinds),
        ).fetchall()
        for r in rows:
            by_turn[int(r['turn_id'])].append(r['text'])
    return {tid: '\n'.join(parts) for tid, parts in by_turn.items()}


def fetch_turn_context(
    lake: sqlite3.Connection,
    session_key: str,
    center_seq: int,
    before: int = 4,
    after: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch surrounding turns + tool calls before and after center_seq in one session."""
    lo = max(1, center_seq - before)
    hi = center_seq + after
    rows = lake.execute(
        """
        SELECT turn_id, seq, timestamp, role, origin_kind, origin_detail, model, text_preview
        FROM turns
        WHERE session_key = ? AND seq BETWEEN ? AND ? AND seq != ?
        ORDER BY seq ASC
        """,
        (session_key, lo, hi, center_seq),
    ).fetchall()
    if not rows:
        return ([], [])
    tids = [int(r['turn_id']) for r in rows]
    ph = ','.join('?' * len(tids))
    block_texts: dict[int, list[str]] = defaultdict(list)
    for b in lake.execute(
        f"""
        SELECT turn_id, kind, tool_name, text
        FROM blocks
        WHERE turn_id IN ({ph}) AND kind IN ('text', 'error', 'tool_call', 'tool_result')
        ORDER BY turn_id ASC, ordinal ASC
        """,
        tids,
    ):
        txt = (b['text'] or '').strip()
        if b['kind'] == 'tool_call':
            block_texts[int(b['turn_id'])].append(f"[tool_call:{b['tool_name'] or '?'}] {one_line(txt, 140)}")
        elif txt:
            block_texts[int(b['turn_id'])].append(txt)

    tool_calls: dict[int, list[str]] = defaultdict(list)
    for ti in lake.execute(
        f"""
        SELECT request_turn_id, tool_name, canonical_tool, is_error, exit_code, arguments_json
        FROM tool_invocations
        WHERE request_turn_id IN ({ph})
        ORDER BY invocation_id ASC
        """,
        tids,
    ):
        rtid = int(ti['request_turn_id'])
        err_tag = f' ERR(exit={ti["exit_code"]})' if ti['is_error'] else ''
        arg_preview = one_line(ti['arguments_json'], 120) if ti['arguments_json'] else ''
        tool_calls[rtid].append(f"{ti['tool_name']}({ti['canonical_tool']}){err_tag}: {arg_preview}")

    before_list: list[dict[str, Any]] = []
    after_list: list[dict[str, Any]] = []
    for r in rows:
        tid = int(r['turn_id'])
        combined = '\n'.join(block_texts.get(tid, [])) or (r['text_preview'] or '')
        item = {
            'seq': int(r['seq']),
            'timestamp': r['timestamp'],
            'role': r['role'],
            'origin_kind': r['origin_kind'],
            'model': r['model'],
            'text': clip(combined, 600),
            'tools': tool_calls.get(tid, [])[:5],
        }
        if item['seq'] < center_seq:
            before_list.append(item)
        else:
            after_list.append(item)
    return (before_list, after_list)


def build_dossier(
    slug: str,
    projects: list[str],
    include_chief_query: str | None,
    chief_projects: list[str],
    out_dir: Path,
    lake_db: Path,
    fts_db: Path | None,
) -> dict[str, Any]:
    lake = open_ro(lake_db)
    fts = open_ro(fts_db) if (fts_db and fts_db.exists()) else None
    try:
        return _build_dossier_impl(
            lake=lake,
            fts=fts,
            lake_db=lake_db,
            fts_db=fts_db,
            slug=slug,
            projects=projects,
            include_chief_query=include_chief_query,
            chief_projects=chief_projects,
            out_dir=out_dir,
        )
    finally:
        lake.close()
        if fts is not None:
            fts.close()


def _build_dossier_impl(
    *,
    lake: sqlite3.Connection,
    fts: sqlite3.Connection | None,
    lake_db: Path,
    fts_db: Path | None,
    slug: str,
    projects: list[str],
    include_chief_query: str | None,
    chief_projects: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lake_stat = os.stat(lake_db)
    lake_mtime_utc = datetime.fromtimestamp(lake_stat.st_mtime, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    fts_stat = os.stat(fts_db) if (fts_db and fts_db.exists()) else None
    fts_mtime_utc = (
        datetime.fromtimestamp(fts_stat.st_mtime, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        if fts_stat else None
    )

    # 1. Load primary project sessions
    proj_ph = ','.join('?' * len(projects))
    proj_sessions_rows = lake.execute(
        f"""
        SELECT session_key, harness, host, native_id, agent_id, agent_role,
               parent_session_key, root_session_key, nesting_depth, cwd, project_name,
               title, model, started_at, ended_at, started_ms, ended_ms, duration_ms,
               turn_count, human_message_count, relay_message_count, automation_message_count,
               tool_call_count, thinking_block_count, input_tokens, output_tokens,
               cache_read_tokens, cache_write_tokens, reasoning_tokens, cost_usd,
               source_origin, source_ref
        FROM sessions
        WHERE project_name IN ({proj_ph})
        ORDER BY COALESCE(started_ms, 0) ASC, session_key ASC
        """,
        projects,
    ).fetchall()
    proj_sessions: dict[str, dict[str, Any]] = {r['session_key']: dict(r) for r in proj_sessions_rows}
    proj_keys = list(proj_sessions.keys())

    # 2. Load linked chief / cross-project matched turns via FTS5 (optional)
    chief_matched_turns: dict[tuple[str, int], dict[str, Any]] = {}
    chief_sessions: dict[str, dict[str, Any]] = {}
    if include_chief_query and fts is not None and chief_projects:
        q_fts = fts_phrase(include_chief_query)
        c_ph = ','.join('?' * len(chief_projects))
        hits = fts.execute(
            f"""
            SELECT DISTINCT session_key, turn_seq, origin_kind, block_kind, project_name, harness, host
            FROM fts_blocks
            WHERE project_name IN ({c_ph})
              AND fts_blocks MATCH ?
            """,
            (*chief_projects, q_fts),
        ).fetchall()
        matched_chief_keys = sorted({h['session_key'] for h in hits if h['session_key'] not in proj_sessions})
        for chunk in batched(matched_chief_keys, 400):
            ph = ','.join('?' * len(chunk))
            for r in lake.execute(
                f"""
                SELECT session_key, harness, host, native_id, parent_session_key, cwd, project_name,
                       title, model, started_at, ended_at, started_ms, ended_ms, duration_ms,
                       turn_count, human_message_count, relay_message_count, automation_message_count
                FROM sessions
                WHERE session_key IN ({ph})
                """,
                chunk,
            ):
                chief_sessions[r['session_key']] = dict(r)

        # Fetch the exact matching turns in chief sessions
        pairs_by_sess: dict[str, set[int]] = defaultdict(set)
        for h in hits:
            sk = h['session_key']
            if sk in chief_sessions:
                pairs_by_sess[sk].add(int(h['turn_seq']))
        for sk in sorted(pairs_by_sess):
            seqs = sorted(pairs_by_sess[sk])
            for chunk in batched(seqs, 400):
                ph = ','.join('?' * len(chunk))
                for r in lake.execute(
                    f"""
                    SELECT turn_id, session_key, seq, timestamp, timestamp_ms, role,
                           origin_kind, origin_detail, model, text_preview
                    FROM turns
                    WHERE session_key = ? AND seq IN ({ph})
                    ORDER BY seq ASC
                    """,
                    (sk, *chunk),
                ):
                    chief_matched_turns[(sk, int(r['seq']))] = dict(r)

    # 3. Aggregate turn counts, costs, and human turns across primary project sessions
    origin_counts_proj: Counter[str] = Counter()
    origin_detail_counts: Counter[tuple[str, str, str, str]] = Counter()
    human_turns_all: list[dict[str, Any]] = []

    # Cost/token accumulators (primary project sessions ONLY — never inflated by chief!)
    total_tokens = {
        'input_tokens': 0,
        'output_tokens': 0,
        'cache_read_tokens': 0,
        'cache_write_tokens': 0,
        'reasoning_tokens': 0,
        'billed_output_tokens': 0,
    }
    cost_total_usd = 0.0
    cost_exact_usd = 0.0
    cost_est_usd = 0.0
    recorded_cost_usd = 0.0
    opencode_claude_provider_usd = 0.0

    def empty_bucket() -> dict[str, Any]:
        return {
            'sessions': set(),
            'turns': 0,
            'input_tokens': 0,
            'output_tokens': 0,
            'cache_read_tokens': 0,
            'cache_write_tokens': 0,
            'reasoning_tokens': 0,
            'billed_output_tokens': 0,
            'list_price_usd': 0.0,
            'estimated_usd': 0.0,
            'recorded_usd': 0.0,
        }

    by_host: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_harness: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_host_harness: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_project: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_phase: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_week: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    by_model: dict[str, dict[str, Any]] = defaultdict(empty_bucket)
    model_is_est: dict[str, bool] = {}
    session_costs: dict[str, dict[str, Any]] = {}

    for sk, s in proj_sessions.items():
        session_costs[sk] = {
            'session_key': sk,
            'project_name': s['project_name'] or 'unknown',
            'harness': s['harness'],
            'host': s['host'],
            'model_norm': normalize_model(s['model'])[0],
            'started_at': s['started_at'],
            'duration_ms': s['duration_ms'] or 0,
            'title': s['title'] or '',
            'turns': 0,
            'input_tokens': 0,
            'cache_read_tokens': 0,
            'cache_write_tokens': 0,
            'billed_output_tokens': 0,
            'list_price_usd': 0.0,
            'estimated_usd': 0.0,
            'recorded_usd': 0.0,
        }

    # Scan turns for primary project sessions in batches
    for chunk in batched(proj_keys, 300):
        ph = ','.join('?' * len(chunk))
        rows = lake.execute(
            f"""
            SELECT turn_id, session_key, seq, timestamp, timestamp_ms, role,
                   origin_kind, origin_detail, model,
                   COALESCE(input_tokens, 0) AS input_tokens,
                   COALESCE(output_tokens, 0) AS output_tokens,
                   COALESCE(cache_read_tokens, 0) AS cache_read_tokens,
                   COALESCE(cache_write_tokens, 0) AS cache_write_tokens,
                   COALESCE(reasoning_tokens, 0) AS reasoning_tokens,
                   cost_usd, text_preview
            FROM turns
            WHERE session_key IN ({ph})
            ORDER BY COALESCE(timestamp_ms, 0) ASC, session_key ASC, seq ASC
            """,
            chunk,
        ).fetchall()
        for r in rows:
            sk = r['session_key']
            s = proj_sessions[sk]
            ok = r['origin_kind'] or 'unknown'
            origin_counts_proj[ok] += 1
            origin_detail_counts[(ok, r['origin_detail'] or '', s['harness'], s['host'])] += 1

            if ok == 'human':
                human_turns_all.append({
                    'turn_id': int(r['turn_id']),
                    'session_key': sk,
                    'seq': int(r['seq']),
                    'timestamp': r['timestamp'] or s['started_at'],
                    'timestamp_ms': r['timestamp_ms'] or s['started_ms'] or 0,
                    'role': r['role'],
                    'origin_kind': ok,
                    'origin_detail': r['origin_detail'] or '',
                    'text_preview': r['text_preview'] or '',
                    'project_name': s['project_name'] or '',
                    'harness': s['harness'],
                    'host': s['host'],
                    'title': s['title'] or '',
                    'is_child': s['parent_session_key'] is not None,
                    'scope': 'project',
                })

            it = int(r['input_tokens'])
            ot = int(r['output_tokens'])
            cr = int(r['cache_read_tokens'])
            cw = int(r['cache_write_tokens'])
            rt = int(r['reasoning_tokens'])
            rc = float(r['cost_usd']) if r['cost_usd'] else 0.0
            if it or ot or cr or cw or rt or rc:
                raw_model = r['model'] or s['model']
                usd, is_est, nm, billed_out = calc_turn_cost(
                    s['harness'], raw_model, it, ot, cr, cw, rt, rc
                )
                _, prov = normalize_model(raw_model)
                if not prov and s['model']:
                    _, prov = normalize_model(s['model'])
                if s['harness'] == 'opencode' and prov == 'claude-code':
                    opencode_claude_provider_usd += usd

                total_tokens['input_tokens'] += it
                total_tokens['output_tokens'] += ot
                total_tokens['cache_read_tokens'] += cr
                total_tokens['cache_write_tokens'] += cw
                total_tokens['reasoning_tokens'] += rt
                total_tokens['billed_output_tokens'] += billed_out
                cost_total_usd += usd
                if is_est:
                    cost_est_usd += usd
                else:
                    cost_exact_usd += usd
                recorded_cost_usd += rc

                wk = iso_week(r['timestamp'] or s['started_at'])
                hh_key = f"{s['host']} / {s['harness']}"
                phase_key = f"{s['project_name'] or 'unknown'} ({s['host']}, {s['harness']})"
                model_is_est[nm] = model_is_est.get(nm, False) or is_est

                for bmap, bkey in (
                    (by_host, s['host']),
                    (by_harness, s['harness']),
                    (by_host_harness, hh_key),
                    (by_project, s['project_name'] or 'unknown'),
                    (by_phase, phase_key),
                    (by_week, wk),
                    (by_model, nm),
                ):
                    b = bmap[bkey]
                    b['sessions'].add(sk)
                    b['turns'] += 1
                    b['input_tokens'] += it
                    b['output_tokens'] += ot
                    b['cache_read_tokens'] += cr
                    b['cache_write_tokens'] += cw
                    b['reasoning_tokens'] += rt
                    b['billed_output_tokens'] += billed_out
                    b['list_price_usd'] += usd
                    if is_est:
                        b['estimated_usd'] += usd
                    b['recorded_usd'] += rc

                sc = session_costs[sk]
                sc['turns'] += 1
                sc['input_tokens'] += it
                sc['cache_read_tokens'] += cr
                sc['cache_write_tokens'] += cw
                sc['billed_output_tokens'] += billed_out
                sc['list_price_usd'] += usd
                if is_est:
                    sc['estimated_usd'] += usd
                sc['recorded_usd'] += rc
                if nm != 'unknown' and sc['model_norm'] == 'unknown':
                    sc['model_norm'] = nm

    # Add matched chief human turns into human_turns_all (tagged scope='chief')
    chief_origin_counts: Counter[str] = Counter()
    for (_sk, _seq), r in sorted(chief_matched_turns.items()):
        ok = r['origin_kind'] or 'unknown'
        chief_origin_counts[ok] += 1
        if ok == 'human':
            s = chief_sessions[r['session_key']]
            human_turns_all.append({
                'turn_id': int(r['turn_id']),
                'session_key': r['session_key'],
                'seq': int(r['seq']),
                'timestamp': r['timestamp'] or s['started_at'],
                'timestamp_ms': r['timestamp_ms'] or s['started_ms'] or 0,
                'role': r['role'],
                'origin_kind': ok,
                'origin_detail': r['origin_detail'] or '',
                'text_preview': r['text_preview'] or '',
                'project_name': s['project_name'] or '',
                'harness': s['harness'],
                'host': s['host'],
                'title': s['title'] or '',
                'is_child': s['parent_session_key'] is not None,
                'scope': 'chief',
            })

    human_turns_all.sort(key=lambda x: (x['timestamp_ms'] or 0, x['session_key'], x['seq']))

    # Fetch full text blocks for all human turns
    human_turn_ids = [h['turn_id'] for h in human_turns_all]
    human_full_texts = fetch_turn_full_text(lake, human_turn_ids)
    for h in human_turns_all:
        h['full_text'] = human_full_texts.get(h['turn_id']) or h['text_preview'] or ''
        h['human_class'] = classify_human_turn(
            h['full_text'], h['is_child'], h['title'], h['seq'], h['scope']
        )

    # Deduplicate mirrored opencode+claude chief turns at the same second with identical text
    direct_human_turns: list[dict[str, Any]] = []
    delegated_human_turns: list[dict[str, Any]] = []
    injected_human_turns: list[dict[str, Any]] = []
    seen_chief_mirrors: set[tuple[str, str]] = set()
    for h in human_turns_all:
        if h['human_class'] == 'direct_typed':
            if h['scope'] == 'chief':
                # Deduplicate identical text mirrored between opencode & claude on same host/minute
                dedup_key = (h['host'], (h['timestamp'] or '')[:16], re.sub(r'\s+', ' ', h['full_text'])[:160].lower())
                if dedup_key in seen_chief_mirrors:
                    h['is_mirror_dup'] = True
                else:
                    seen_chief_mirrors.add(dedup_key)
                    h['is_mirror_dup'] = False
            else:
                h['is_mirror_dup'] = False
            direct_human_turns.append(h)
        elif h['human_class'] == 'delegated_brief':
            delegated_human_turns.append(h)
        else:
            injected_human_turns.append(h)

    # -----------------------------------------------------------------------
    # 4. Build 01-human-timeline.md
    # -----------------------------------------------------------------------
    census_totals: Counter[str] = Counter()
    weekly_census: dict[str, Counter[str]] = defaultdict(Counter)
    for h in direct_human_turns:
        if h.get('is_mirror_dup'):
            continue
        cts = census_types_for(h['full_text'])
        h['census_types'] = cts
        wk = iso_week(h['timestamp'])
        for c in cts:
            census_totals[c] += 1
            weekly_census[wk][c] += 1

    human_md_lines: list[str] = [
        f'# Human Timeline & Message Census — `{slug}`',
        '',
        f'- **Primary projects:** {", ".join(f"`{p}`" for p in projects)} ({fmt_int(len(proj_sessions))} sessions)',
    ]
    if include_chief_query:
        human_md_lines.append(
            f'- **Linked chief / coordination query:** `{include_chief_query}` across {", ".join(f"`{p}`" for p in chief_projects)} ({fmt_int(len(chief_sessions))} matched sessions, {fmt_int(len(chief_matched_turns))} matched turns)'
        )
    human_md_lines += [
        f'- **Source DB:** `{lake_db}` (mtime `{lake_mtime_utc}`, {fmt_int(lake_stat.st_size)} bytes)',
        '',
        '## Origin Integrity Breakdown (Project Sessions)',
        '',
        'Non-human turns (`relay`, `automation`, `agent`, `tool`) are strictly separated from `origin_kind = \'human\'` so human authorship is never confused with relays or harness automation.',
        '',
        '| Origin Kind | Project Turns | Matched Chief Turns |',
        '| --- | ---: | ---: |',
    ]
    for ok in ('human', 'relay', 'automation', 'agent', 'tool', 'unknown'):
        human_md_lines.append(
            f'| `{ok}` | {fmt_int(origin_counts_proj.get(ok, 0))} | {fmt_int(chief_origin_counts.get(ok, 0))} |'
        )
    human_md_lines += [
        '',
        '### Sub-classification of `origin_kind = \'human\'` Turns',
        '',
        f'- **Direct user-typed turns:** {fmt_int(len(direct_human_turns))} ({fmt_int(sum(1 for h in direct_human_turns if not h.get("is_mirror_dup")))} unique after mirrored-chief dedup)',
        f'- **Delegated / worker briefs (stored as `human`):** {fmt_int(len(delegated_human_turns))}',
        f'- **Injected wrappers / replays (stored as `human`):** {fmt_int(len(injected_human_turns))}',
        '',
        '## Message Census (Spec v2.1 Rule 2 — Unique Direct Human Messages)',
        '',
        '| Census Category | Count |',
        '| --- | ---: |',
    ]
    for cat, cnt in census_totals.most_common():
        human_md_lines.append(f'| `{cat}` | {fmt_int(cnt)} |')
    human_md_lines += [
        '',
        '### Weekly Tally: Status Questions / Stall Alarms, Pushes, Throttles, Stops',
        '',
        '| ISO Week | Status / Stall | Push | Throttle | Stop | Method Change | Complaint |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for wk in sorted(weekly_census):
        wc = weekly_census[wk]
        human_md_lines.append(
            f"| `{wk}` | {wc['status_question']} | {wc['push']} | {wc['throttle']} | {wc['stop']} | {wc['method_change']} | {wc['complaint']} |"
        )

    human_md_lines += [
        '',
        '## Chronological Direct Human Messages',
        '',
        'Every entry cites its exact `[session_key#seq]` (all rows here have `origin_kind = \'human\'`).',
        '',
    ]
    cur_day = None
    cur_sess = None
    for h in direct_human_turns:
        if h.get('is_mirror_dup'):
            continue
        day = (h['timestamp'] or 'unknown')[:10]
        if day != cur_day:
            cur_day = day
            cur_sess = None
            human_md_lines.append(f'### {day}')
            human_md_lines.append('')
        sk = h['session_key']
        if sk != cur_sess:
            cur_sess = sk
            title_s = f' — {one_line(h["title"], 90)}' if h['title'] else ''
            human_md_lines.append(
                f'#### `{sk}` (`{h["scope"]}` · `{h["project_name"]}` · `{h["harness"]}` @ `{h["host"]}`){title_s}'
            )
            human_md_lines.append('')
        tags = ', '.join(h.get('census_types', ['other']))
        txt = clip(extract_clean_user_text(h['full_text']), 1500)
        # Render as quoted block with exact citation
        human_md_lines.append(
            f'- **{fmt_ts(h["timestamp"])}** `[{sk}#{h["seq"]}]` (`{tags}`):'
        )
        for line in txt.splitlines():
            human_md_lines.append(f'  > {line}')
        human_md_lines.append('')

    # Compact appendix for delegated briefs & injected wrappers (so ALL origin_kind='human' turns are accounted for)
    human_md_lines += [
        '## Appendix A: Delegated Worker Briefs & Injected Wrappers (`origin_kind = \'human\'`)',
        '',
        f'Total: {fmt_int(len(delegated_human_turns))} delegated/worker briefs, {fmt_int(len(injected_human_turns))} injected/replay wrappers (and {fmt_int(sum(1 for h in direct_human_turns if h.get("is_mirror_dup")))} mirrored chief duplicates).',
        '',
        '| Timestamp (UTC) | Citation | Class | Scope / Project | Harness / Host | Preview |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    appendix_rows = sorted(
        delegated_human_turns + injected_human_turns + [h for h in direct_human_turns if h.get('is_mirror_dup')],
        key=lambda x: (x['timestamp_ms'] or 0, x['session_key'], x['seq']),
    )
    # Keep appendix bounded if huge while printing full counts and first 250 + last 50
    if len(appendix_rows) > 300:
        shown = appendix_rows[:250] + appendix_rows[-50:]
        omitted = len(appendix_rows) - len(shown)
    else:
        shown = appendix_rows
        omitted = 0
    for h in shown:
        cls = 'mirror_dup' if h.get('is_mirror_dup') else h['human_class']
        human_md_lines.append(
            f"| {fmt_ts(h['timestamp'])} | `[{h['session_key']}#{h['seq']}]` | `{cls}` | `{h['scope']}:{h['project_name']}` | `{h['harness']}/{h['host']}` | {md_escape_cell(one_line(h['full_text'], 140))} |"
        )
    if omitted:
        human_md_lines.append(f'\n*({fmt_int(omitted)} middle delegated/injected wrapper rows omitted for readability; all {fmt_int(len(appendix_rows))} remain indexed in `session-lake.sqlite`.)*')

    # Appendix B: Relay & Automation origin_detail rollup
    human_md_lines += [
        '',
        '## Appendix B: Separate `relay` and `automation` Turn Summary',
        '',
        '| Origin Kind | Origin Detail | Harness | Host | Turns |',
        '| --- | --- | --- | --- | ---: |',
    ]
    for (ok, detail, harness, host), cnt in sorted(origin_detail_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if ok in ('relay', 'automation', 'unknown'):
            human_md_lines.append(f'| `{ok}` | `{detail or "-"}` | `{harness}` | `{host}` | {fmt_int(cnt)} |')

    (out_dir / '01-human-timeline.md').write_text('\n'.join(human_md_lines) + '\n', encoding='utf-8')

    # -----------------------------------------------------------------------
    # 5. Build 02-artifacts-and-rules.md (Artifacts + Rule 4 Governance Trace)
    # -----------------------------------------------------------------------
    matched_artifact_ids: set[int] = set()
    # Direct SQL match on harness_artifacts
    like_terms = sorted({p.lower() for p in projects} | ({include_chief_query.lower()} if include_chief_query else set()))
    all_art_rows = lake.execute(
        """
        SELECT artifact_id, harness, host, session_key, project_name, cwd,
               artifact_kind, name, relative_path, content_text, byte_size, updated_at, source_ref
        FROM harness_artifacts
        ORDER BY COALESCE(updated_at, '') ASC, artifact_id ASC
        """
    ).fetchall()
    artifacts: list[dict[str, Any]] = []
    proj_key_set = set(proj_keys)
    for r in all_art_rows:
        aid = int(r['artifact_id'])
        hay = ' '.join(
            str(x or '').lower()
            for x in (r['project_name'], r['cwd'], r['name'], r['relative_path'], r['source_ref'])
        )
        if (
            (r['project_name'] and r['project_name'] in projects)
            or (r['session_key'] and r['session_key'] in proj_key_set)
            or any(term in hay for term in like_terms)
        ):
            matched_artifact_ids.add(aid)
            artifacts.append(dict(r))

    # Also match via fts_artifacts if available
    if fts is not None:
        fts_art_ids: set[int] = set()
        for term in like_terms:
            try:
                for hr in fts.execute(
                    'SELECT artifact_id FROM fts_artifacts WHERE fts_artifacts MATCH ?',
                    (fts_phrase(term),),
                ):
                    fts_art_ids.add(int(hr['artifact_id']))
            except sqlite3.OperationalError:
                pass
        missing_aids = sorted(fts_art_ids - matched_artifact_ids)
        for chunk in batched(missing_aids, 400):
            ph = ','.join('?' * len(chunk))
            for r in lake.execute(
                f"""
                SELECT artifact_id, harness, host, session_key, project_name, cwd,
                       artifact_kind, name, relative_path, content_text, byte_size, updated_at, source_ref
                FROM harness_artifacts
                WHERE artifact_id IN ({ph})
                ORDER BY COALESCE(updated_at, '') ASC, artifact_id ASC
                """,
                chunk,
            ):
                matched_artifact_ids.add(int(r['artifact_id']))
                artifacts.append(dict(r))

    artifacts.sort(key=lambda a: (a['updated_at'] or '', a['artifact_id']))

    # Rule / cap / stop / strategy / spec-revision trace across project + matched chief turns
    rule_events: list[dict[str, Any]] = []
    spec_revisions: list[dict[str, Any]] = []
    seen_rule_keys: set[tuple[str, str]] = set()
    seen_spec_keys: set[tuple[str, str]] = set()

    # Check direct human turns + matched chief turns (both human and agent!)
    candidate_rule_turns: list[dict[str, Any]] = []
    for h in direct_human_turns:
        if not h.get('is_mirror_dup'):
            candidate_rule_turns.append({
                'turn_id': h['turn_id'],
                'session_key': h['session_key'],
                'seq': h['seq'],
                'timestamp': h['timestamp'],
                'timestamp_ms': h['timestamp_ms'],
                'origin_kind': h['origin_kind'],
                'role': h['role'],
                'harness': h['harness'],
                'host': h['host'],
                'scope': h['scope'],
                'project_name': h['project_name'],
                'text': h['full_text'],
            })

    # Fetch full text of matched chief non-human (agent/tool/relay) turns (including thinking summaries)
    chief_nonhuman = [r for r in chief_matched_turns.values() if r['origin_kind'] != 'human']
    chief_nh_texts = fetch_turn_full_text(lake, [int(r['turn_id']) for r in chief_nonhuman], include_thinking=True)
    for r in chief_nonhuman:
        s = chief_sessions[r['session_key']]
        candidate_rule_turns.append({
            'turn_id': int(r['turn_id']),
            'session_key': r['session_key'],
            'seq': int(r['seq']),
            'timestamp': r['timestamp'] or s['started_at'],
            'timestamp_ms': r['timestamp_ms'] or s['started_ms'] or 0,
            'origin_kind': r['origin_kind'] or 'unknown',
            'role': r['role'],
            'harness': s['harness'],
            'host': s['host'],
            'scope': 'chief',
            'project_name': s['project_name'] or '',
            'text': chief_nh_texts.get(int(r['turn_id'])) or r['text_preview'] or '',
        })

    # Also query FTS inside primary projects + chief for high-signal governance phrases & spec revisions
    if fts is not None:
        fts_gov_queries = [
            ('daily_cap_or_budget', '"1,500 credits" OR "1500 credits" OR "credits per day" OR "daily cap" OR "credit budget"'),
            ('strategy_or_method_rule', '"changed strategy" OR "test answer key" OR "only now and then" OR "you do the playing" OR "standing order" OR "half-day rule"'),
            ('stop_or_park_rule', '"full stop" OR "warnings only" OR "TON of token spend"'),
            ('provider_or_safety_block', '"safety things" OR "provider block" OR "safety stop" OR "content policy"'),
        ]
        all_scope_projs = list(dict.fromkeys(list(projects) + (list(chief_projects) if include_chief_query else [])))
        sp_ph = ','.join('?' * len(all_scope_projs))
        gov_extra_keys: dict[str, set[int]] = defaultdict(set)
        for _cat, gq in fts_gov_queries:
            try:
                for hr in fts.execute(
                    f"""
                    SELECT session_key, turn_seq
                    FROM fts_blocks
                    WHERE project_name IN ({sp_ph})
                      AND fts_blocks MATCH ?
                    ORDER BY started_at ASC
                    LIMIT 80
                    """,
                    (*all_scope_projs, gq),
                ):
                    sk = hr['session_key']
                    if sk not in proj_sessions and sk not in chief_sessions:
                        continue
                    gov_extra_keys[sk].add(int(hr['turn_seq']))
            except sqlite3.OperationalError:
                pass

        # Spec / Lead doc revision & overclaim queries strictly within primary projects
        spec_queries = [
            '"CHARACTER.md" AND ("superseded" OR "contradiction" OR "uncorroborated" OR "Cancel binding")',
            '"LEAD.md" AND ("Manual navigation" OR "maintenance frontend")',
            '"LEAD.md" AND ("gate rejected" OR "superseded" OR "Handed to:")',
            '"PROJECT.md" AND ("occasional" OR "cap" OR "parked" OR "standing order")',
        ]
        spec_extra_keys: dict[str, set[int]] = defaultdict(set)
        for sq in spec_queries:
            try:
                for hr in fts.execute(
                    f"""
                    SELECT session_key, turn_seq
                    FROM fts_blocks
                    WHERE project_name IN ({proj_ph})
                      AND fts_blocks MATCH ?
                    ORDER BY bm25(fts_blocks) ASC
                    LIMIT 50
                    """,
                    (*projects, sq),
                ):
                    spec_extra_keys[hr['session_key']].add(int(hr['turn_seq']))
            except sqlite3.OperationalError:
                pass

        # Materialize extra turns
        existing_pairs = {(c['session_key'], c['seq']) for c in candidate_rule_turns}
        extra_turn_rows: list[dict[str, Any]] = []
        for sk in sorted(set(gov_extra_keys) | set(spec_extra_keys)):
            seqs = sorted((gov_extra_keys.get(sk, set()) | spec_extra_keys.get(sk, set())) - {sq for (k, sq) in existing_pairs if k == sk})
            if not seqs:
                continue
            s = proj_sessions.get(sk) or chief_sessions.get(sk)
            if not s:
                continue
            sc_label = 'project' if sk in proj_sessions else 'chief'
            for chunk in batched(seqs, 400):
                ph = ','.join('?' * len(chunk))
                for r in lake.execute(
                    f"""
                    SELECT turn_id, session_key, seq, timestamp, timestamp_ms, role, origin_kind, text_preview
                    FROM turns
                    WHERE session_key = ? AND seq IN ({ph})
                    """,
                    (sk, *chunk),
                ):
                    extra_turn_rows.append({
                        'turn_id': int(r['turn_id']),
                        'session_key': sk,
                        'seq': int(r['seq']),
                        'timestamp': r['timestamp'] or s['started_at'],
                        'timestamp_ms': r['timestamp_ms'] or s['started_ms'] or 0,
                        'origin_kind': r['origin_kind'] or 'unknown',
                        'role': r['role'],
                        'harness': s['harness'],
                        'host': s['host'],
                        'scope': sc_label,
                        'project_name': s['project_name'] or '',
                        'text_preview': r['text_preview'] or '',
                    })
        extra_texts = fetch_turn_full_text(lake, [r['turn_id'] for r in extra_turn_rows], include_thinking=True)
        for r in extra_turn_rows:
            r['text'] = extra_texts.get(r['turn_id']) or r['text_preview']
            candidate_rule_turns.append(r)

    candidate_rule_turns.sort(key=lambda x: (x['timestamp_ms'] or 0, x['session_key'], x['seq']))

    for c in candidate_rule_turns:
        txt = c['text'] or ''
        if not txt:
            continue
        # Skip raw conversation-history replay blobs
        if txt.lstrip().startswith(('<conversation_history>', '<conversation-checkpoint>')):
            continue
        for cat, pat in RULE_TRACE_PATTERNS:
            m = pat.search(txt)
            if m:
                start = max(0, m.start() - 160)
                end = min(len(txt), m.end() + 260)
                excerpt = one_line(txt[start:end], 360)
                dk = (cat, (c['timestamp'] or '')[:13], excerpt[:80].lower())
                if dk not in seen_rule_keys:
                    seen_rule_keys.add(dk)
                    rule_events.append({
                        'category': cat,
                        'timestamp': c['timestamp'],
                        'timestamp_ms': c['timestamp_ms'],
                        'session_key': c['session_key'],
                        'seq': c['seq'],
                        'origin_kind': c['origin_kind'],
                        'role': c['role'],
                        'harness': c['harness'],
                        'host': c['host'],
                        'scope': c['scope'],
                        'matched': m.group(0),
                        'excerpt': excerpt,
                    })
        if c['scope'] == 'project':
            ms = SPEC_REVISION_RE.search(txt)
            if ms:
                start = max(0, ms.start() - 80)
                end = min(len(txt), ms.end() + 260)
                excerpt = one_line(txt[start:end], 420)
                dk = (c['session_key'], excerpt[:90].lower())
                if dk not in seen_spec_keys:
                    seen_spec_keys.add(dk)
                    spec_revisions.append({
                        'timestamp': c['timestamp'],
                        'timestamp_ms': c['timestamp_ms'],
                        'session_key': c['session_key'],
                        'seq': c['seq'],
                        'origin_kind': c['origin_kind'],
                        'harness': c['harness'],
                        'host': c['host'],
                        'excerpt': excerpt,
                    })

    art_md_lines: list[str] = [
        f'# Harness Artifacts, Rules & Limits Trace — `{slug}`',
        '',
        'Supports Extraction Spec v2.1 Rule 4 (tracing every rule, cap, stop, method change, and provider block to its originator — human vs agent — and across restarts/handoffs).',
        '',
        f'## Part A: Matching Harness Artifacts ({fmt_int(len(artifacts))} artifacts)',
        '',
    ]
    if artifacts:
        art_md_lines += [
            '| ID | Updated (UTC) | Harness | Host | Kind | Name | Bytes | Linked Session |',
            '| ---: | --- | --- | --- | --- | --- | ---: | --- |',
        ]
        for a in artifacts:
            sk_cell = f'`{a["session_key"]}`' if a['session_key'] else '-'
            art_md_lines.append(
                f"| {a['artifact_id']} | {fmt_ts(a['updated_at'])} | `{a['harness']}` | `{a['host']}` | `{a['artifact_kind']}` | `{md_escape_cell(a['name'])}` | {fmt_int(a['byte_size'] or 0)} | {sk_cell} |"
            )
        art_md_lines += ['', '### Artifact Excerpts', '']
        for a in artifacts[:80]:
            art_md_lines.append(
                f"#### Artifact #{a['artifact_id']}: `{a['name']}` (`{a['harness']}/{a['host']}`, `{a['artifact_kind']}`, {fmt_ts(a['updated_at'])})"
            )
            if a['relative_path']:
                art_md_lines.append(f"- **Path:** `{a['relative_path']}`")
            if a['session_key']:
                art_md_lines.append(f"- **Session:** `{a['session_key']}`")
            art_md_lines.append('')
            art_md_lines.append('```markdown')
            art_md_lines.append(clip(a['content_text'] or '', 1800))
            art_md_lines.append('```')
            art_md_lines.append('')
        if len(artifacts) > 80:
            art_md_lines.append(f'*({len(artifacts) - 80} additional artifacts listed in index table above.)*\n')
    else:
        art_md_lines.append('*No matching `harness_artifacts` rows found for this slice.*\n')

    # Select balanced per-category rule events so no single noisy category crowds out caps/strategy/stops
    events_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in rule_events:
        events_by_cat[ev['category']].append(ev)
    selected_rule_events: list[dict[str, Any]] = []
    for cat in sorted(events_by_cat):
        evs = events_by_cat[cat]
        # Prefer chief/human governance turns first when capping a noisy category
        if len(evs) > 60:
            priority = [e for e in evs if e['scope'] == 'chief' or e['origin_kind'] == 'human']
            rest = [e for e in evs if e not in priority]
            chosen = priority[:50] + rest[:max(0, 60 - len(priority[:50]))]
        else:
            chosen = evs
        selected_rule_events.extend(chosen)
    selected_rule_events.sort(key=lambda e: (e['timestamp_ms'] or 0, e['session_key'], e['seq'], e['category']))

    art_md_lines += [
        f'## Part B: Rules, Caps, Stops & Method Changes Trace ({fmt_int(len(selected_rule_events))} shown of {fmt_int(len(rule_events))} hits)',
        '',
        'Each row records `origin_kind` (`human` vs `agent` vs `tool`) so an agent-made rule is never misattributed to the user.',
        '',
        '| Timestamp (UTC) | Citation | Origin | Scope | Category | Match | Excerpt |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for ev in selected_rule_events:
        art_md_lines.append(
            f"| {fmt_ts(ev['timestamp'])} | `[{ev['session_key']}#{ev['seq']}]` | `{ev['origin_kind']}` | `{ev['scope']}` | `{ev['category']}` | `{md_escape_cell(ev['matched'])}` | {md_escape_cell(ev['excerpt'])} |"
        )

    art_md_lines += [
        '',
        f'## Part C: Key Spec / Lead Document Revisions & Overclaim Trail ({fmt_int(len(spec_revisions))} hits)',
        '',
        'Surfaces `LEAD.md`, `CHARACTER.md`, `PROJECT.md`, `GAPS.md`, and `SPEC.md` handoffs, supersessions, and `UNKNOWN`/`PARTIAL` corrections directly from project transcripts.',
        '',
        '| Timestamp (UTC) | Citation | Origin | Harness / Host | Excerpt |',
        '| --- | --- | --- | --- | --- |',
    ]
    for sr in spec_revisions[:120]:
        art_md_lines.append(
            f"| {fmt_ts(sr['timestamp'])} | `[{sr['session_key']}#{sr['seq']}]` | `{sr['origin_kind']}` | `{sr['harness']}/{sr['host']}` | {md_escape_cell(sr['excerpt'])} |"
        )

    (out_dir / '02-artifacts-and-rules.md').write_text('\n'.join(art_md_lines) + '\n', encoding='utf-8')

    # -----------------------------------------------------------------------
    # 6. Build 03-costs-and-spends.md
    # -----------------------------------------------------------------------
    cost_md_lines: list[str] = [
        f'# Costs & Token Spends — `{slug}`',
        '',
        'Deterministic list-price calculation from `session-lake.sqlite` turn-level token usage across primary project sessions only (linked chief sessions excluded from project spend).',
        '',
        '## Summary',
        '',
        f'- **Primary project sessions:** {fmt_int(len(proj_sessions))}',
        f'- **Total list-price USD (all harnesses):** **{fmt_usd(cost_total_usd)}** (exact catalog: {fmt_usd(cost_exact_usd)}; estimated aliases: {fmt_usd(cost_est_usd)})',
        f'- **Recorded provider `cost_usd` in DB:** {fmt_usd(recorded_cost_usd)}',
        f'- **Tokens:** input {fmt_int(total_tokens["input_tokens"])} · cache read {fmt_int(total_tokens["cache_read_tokens"])} · cache write {fmt_int(total_tokens["cache_write_tokens"])} · output {fmt_int(total_tokens["output_tokens"])} · reasoning {fmt_int(total_tokens["reasoning_tokens"])} · billed output {fmt_int(total_tokens["billed_output_tokens"])}',
    ]
    if opencode_claude_provider_usd > 0.01:
        cost_md_lines.append(
            f'- **Overlap note (`claude-code` provider inside OpenCode):** {fmt_usd(opencode_claude_provider_usd)} of OpenCode spend used the `claude-code` provider. If separate `claude` harness transcripts were also captured on the same host for those worker runs, compare `opencode` alone vs `claude` alone before summing across harnesses.'
        )

    def render_cost_table(title: str, col_label: str, bucket_map: dict[str, dict[str, Any]], sort_by_key: bool = False) -> None:
        cost_md_lines.extend([
            '',
            f'## {title}',
            '',
            f'| {col_label} | Sessions | Priced Turns | Input | Cache Read | Cache Write | Billed Output | List Price USD | Est. Portion | % of Total |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        items = sorted(bucket_map.items(), key=(lambda kv: kv[0]) if sort_by_key else (lambda kv: (-kv[1]['list_price_usd'], kv[0])))
        for k, b in items:
            pct = (100.0 * b['list_price_usd'] / cost_total_usd) if cost_total_usd > 0 else 0.0
            label_k = f'`{k}`'
            if title == 'By Model' and model_is_est.get(k):
                label_k += ' *(est)*'
            cost_md_lines.append(
                f"| {label_k} | {fmt_int(len(b['sessions']))} | {fmt_int(b['turns'])} | "
                f"{fmt_int(b['input_tokens'])} | {fmt_int(b['cache_read_tokens'])} | "
                f"{fmt_int(b['cache_write_tokens'])} | {fmt_int(b['billed_output_tokens'])} | "
                f"{fmt_usd(b['list_price_usd'])} | {fmt_usd(b['estimated_usd'])} | {pct:.1f}% |"
            )

    render_cost_table('By Phase (Project × Host × Harness)', 'Phase', by_phase, sort_by_key=False)
    render_cost_table('By ISO Week', 'ISO Week', by_week, sort_by_key=True)
    render_cost_table('By Host × Harness', 'Host / Harness', by_host_harness, sort_by_key=False)
    render_cost_table('By Model', 'Model', by_model, sort_by_key=False)

    # Top 25 most expensive sessions
    top_sessions = sorted(session_costs.values(), key=lambda x: (-x['list_price_usd'], x['session_key']))[:25]
    cost_md_lines.extend([
        '',
        '## Top 25 Most Expensive Sessions',
        '',
        '| # | Session | Project | Harness / Host | Model | Started (UTC) | Turns | Billed Out | Cache Read | List Price USD | % Total | Title |',
        '| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for idx, sc in enumerate(top_sessions, 1):
        pct = (100.0 * sc['list_price_usd'] / cost_total_usd) if cost_total_usd > 0 else 0.0
        cost_md_lines.append(
            f"| {idx} | `[{sc['session_key']}#1]` | `{sc['project_name']}` | `{sc['harness']}/{sc['host']}` | "
            f"`{sc['model_norm']}` | {fmt_ts(sc['started_at'])} | {fmt_int(sc['turns'])} | "
            f"{fmt_int(sc['billed_output_tokens'])} | {fmt_int(sc['cache_read_tokens'])} | "
            f"{fmt_usd(sc['list_price_usd'])} | {pct:.1f}% | {md_escape_cell(one_line(sc['title'], 70))} |"
        )

    # Explicit pricing table used
    used_models = sorted(by_model.keys())
    cost_md_lines.extend([
        '',
        '## Pricing Table Applied (USD per 1M Tokens)',
        '',
        'Billed output = `output_tokens + reasoning_tokens` for `opencode`/`orchestra` (stored separately); `output_tokens` for `claude`/`codex` (reasoning already included).',
        '',
        '| Normalized Model | Input | Output | Cache Read | Cache Write | Basis |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for nm in used_models:
        _nm, price, is_est, basis = resolve_model_price(nm)
        if price:
            cost_md_lines.append(
                f'| `{nm}` | ${price[0]:.3f} | ${price[1]:.3f} | ${price[2]:.3f} | ${price[3]:.3f} | `{"estimate:" + basis if is_est else "catalog"}` |'
            )
        else:
            cost_md_lines.append(f'| `{nm}` | — | — | — | — | `unpriced (recorded cost fallback)` |')

    (out_dir / '03-costs-and-spends.md').write_text('\n'.join(cost_md_lines) + '\n', encoding='utf-8')

    # -----------------------------------------------------------------------
    # 7. Build 04-errors-and-tools.md
    # -----------------------------------------------------------------------
    tool_rollup: dict[str, dict[str, Any]] = defaultdict(lambda: {
        'calls': 0, 'errors': 0, 'dur_sum': 0, 'dur_n': 0, 'dur_max': 0, 'raw_names': Counter(),
    })
    error_clusters: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {
        'count': 0, 'exit_codes': Counter(), 'citations': [], 'sample_raw': '',
    })
    session_err_streaks: dict[str, dict[str, Any]] = {}
    tool_total = 0
    tool_errors_total = 0

    for chunk in batched(proj_keys, 300):
        ph = ','.join('?' * len(chunk))
        rows = lake.execute(
            f"""
            SELECT ti.session_key, ti.tool_name, ti.canonical_tool, ti.duration_ms,
                   ti.status, ti.is_error, ti.exit_code, ti.error_text,
                   substr(ti.output_text, 1, 600) AS output_head,
                   COALESCE(t.seq, 1) AS req_seq,
                   t.timestamp AS req_ts
            FROM tool_invocations ti
            LEFT JOIN turns t ON t.turn_id = ti.request_turn_id
            WHERE ti.session_key IN ({ph})
            ORDER BY ti.session_key ASC, ti.invocation_id ASC
            """,
            chunk,
        ).fetchall()
        cur_sk = None
        cur_streak = 0
        max_streak = 0
        err_cnt = 0
        tot_cnt = 0
        first_err_cite = None
        last_err_cite = None

        def flush_streak(sk_flush: str | None) -> None:
            if sk_flush and (max_streak >= 3 or err_cnt >= 10):
                s = proj_sessions[sk_flush]
                session_err_streaks[sk_flush] = {
                    'session_key': sk_flush,
                    'project_name': s['project_name'] or '',
                    'harness': s['harness'],
                    'host': s['host'],
                    'title': s['title'] or '',
                    'calls': tot_cnt,
                    'errors': err_cnt,
                    'max_streak': max_streak,
                    'first_cite': first_err_cite,
                    'last_cite': last_err_cite,
                }

        for r in rows:
            sk = r['session_key']
            if sk != cur_sk:
                flush_streak(cur_sk)
                cur_sk = sk
                cur_streak = 0
                max_streak = 0
                err_cnt = 0
                tot_cnt = 0
                first_err_cite = None
                last_err_cite = None

            tool_total += 1
            tot_cnt += 1
            ct = r['canonical_tool'] or 'other'
            tr = tool_rollup[ct]
            tr['calls'] += 1
            tr['raw_names'][r['tool_name'] or 'unknown'] += 1
            dur = r['duration_ms']
            if dur is not None and dur >= 0:
                tr['dur_sum'] += dur
                tr['dur_n'] += 1
                if dur > tr['dur_max']:
                    tr['dur_max'] = dur

            is_err = bool(r['is_error']) or (r['exit_code'] is not None and int(r['exit_code']) != 0) or r['status'] == 'error'
            if is_err:
                tool_errors_total += 1
                tr['errors'] += 1
                err_cnt += 1
                cur_streak += 1
                if cur_streak > max_streak:
                    max_streak = cur_streak
                cite = f"[{sk}#{int(r['req_seq'])}]"
                if first_err_cite is None:
                    first_err_cite = cite
                last_err_cite = cite

                sig = normalize_error_sig(r['error_text'], r['output_head'], r['exit_code'])
                ec = error_clusters[(ct, sig)]
                ec['count'] += 1
                if r['exit_code'] is not None:
                    ec['exit_codes'][int(r['exit_code'])] += 1
                if len(ec['citations']) < 5 and cite not in ec['citations']:
                    ec['citations'].append(cite)
                if not ec['sample_raw']:
                    ec['sample_raw'] = one_line(r['error_text'] or r['output_head'] or sig, 160)
            else:
                cur_streak = 0
        flush_streak(cur_sk)

    # Also query idle/quota/error automation turns (e.g., opencode-idle-error)
    idle_error_sessions: list[dict[str, Any]] = []
    for chunk in batched(proj_keys, 300):
        ph = ','.join('?' * len(chunk))
        for r in lake.execute(
            f"""
            SELECT session_key, COUNT(*) AS cnt, MIN(seq) AS first_seq, MAX(seq) AS last_seq,
                   MIN(timestamp) AS first_ts, MAX(timestamp) AS last_ts,
                   MIN(substr(text_preview, 1, 140)) AS sample
            FROM turns
            WHERE session_key IN ({ph})
              AND (origin_detail LIKE '%error%' OR role = 'error')
            GROUP BY session_key
            HAVING COUNT(*) >= 2
            """,
            chunk,
        ):
            idle_error_sessions.append(dict(r))
    idle_error_sessions.sort(key=lambda x: (-x['cnt'], x['session_key']))

    err_md_lines: list[str] = [
        f'# Tool Usage, Recurring Failures & Stall Clusters — `{slug}`',
        '',
        f'- **Total tool invocations (project sessions):** {fmt_int(tool_total)}',
        f'- **Total tool errors (`is_error=1` or `exit_code != 0`):** {fmt_int(tool_errors_total)} ({(100.0 * tool_errors_total / tool_total) if tool_total else 0.0:.2f}%)',
        '',
        '## Canonical Tool Usage Rollup',
        '',
        '| Canonical Tool | Calls | Errors | Error % | Avg ms | Max ms | Top Raw Tools |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for ct, tr in sorted(tool_rollup.items(), key=lambda kv: (-kv[1]['calls'], kv[0])):
        err_pct = (100.0 * tr['errors'] / tr['calls']) if tr['calls'] else 0.0
        avg_ms = int(tr['dur_sum'] / tr['dur_n']) if tr['dur_n'] else 0
        top_raw = ', '.join(f'`{n}` ({c:,})' for n, c in tr['raw_names'].most_common(4))
        err_md_lines.append(
            f"| `{ct}` | {fmt_int(tr['calls'])} | {fmt_int(tr['errors'])} | {err_pct:.2f}% | {fmt_int(avg_ms)} | {fmt_int(tr['dur_max'])} | {top_raw} |"
        )

    err_md_lines.extend([
        '',
        '## Top 30 Recurring Tool Failure Signatures',
        '',
        '| # | Count | Tool | Exit Codes | Normalized Signature | Sample Citations |',
        '| ---: | ---: | --- | --- | --- | --- |',
    ])
    top_errs = sorted(error_clusters.items(), key=lambda kv: (-kv[1]['count'], kv[0]))[:30]
    for idx, ((ct, sig), ec) in enumerate(top_errs, 1):
        ecs = ', '.join(f'{code}×{cnt}' for code, cnt in ec['exit_codes'].most_common(3)) or '-'
        cites = ' '.join(f'`{c}`' for c in ec['citations'])
        err_md_lines.append(
            f"| {idx} | {fmt_int(ec['count'])} | `{ct}` | `{ecs}` | {md_escape_cell(sig)} | {cites} |"
        )

    err_md_lines.extend([
        '',
        '## High-Retry / Consecutive Tool Error Clusters (Sessions)',
        '',
        '| Session | Project | Harness / Host | Calls | Errors | Max Streak | First / Last Error | Title |',
        '| --- | --- | --- | ---: | ---: | ---: | --- | --- |',
    ])
    top_streaks = sorted(
        session_err_streaks.values(),
        key=lambda x: (-x['max_streak'], -x['errors'], x['session_key']),
    )[:25]
    for st in top_streaks:
        err_md_lines.append(
            f"| `{st['session_key']}` | `{st['project_name']}` | `{st['harness']}/{st['host']}` | "
            f"{fmt_int(st['calls'])} | {fmt_int(st['errors'])} | {st['max_streak']} | "
            f"`{st['first_cite']}` → `{st['last_cite']}` | {md_escape_cell(one_line(st['title'], 60))} |"
        )

    if idle_error_sessions:
        err_md_lines.extend([
            '',
            '## Harness / Idle / Quota Error Bursts',
            '',
            '| Session | Count | Window (UTC) | Citations | Sample |',
            '| --- | ---: | --- | --- | --- |',
        ])
        for ie in idle_error_sessions[:25]:
            err_md_lines.append(
                f"| `{ie['session_key']}` | {fmt_int(ie['cnt'])} | {fmt_ts(ie['first_ts'])} → {fmt_ts(ie['last_ts'])} | "
                f"`[{ie['session_key']}#{ie['first_seq']}]` .. `[{ie['session_key']}#{ie['last_seq']}]` | "
                f"{md_escape_cell(one_line(ie['sample'], 100))} |"
            )

    (out_dir / '04-errors-and-tools.md').write_text('\n'.join(err_md_lines) + '\n', encoding='utf-8')

    # -----------------------------------------------------------------------
    # 8. Build 05-steering-windows.md (Both-sides context — Spec v2.1 Rule 5)
    # -----------------------------------------------------------------------
    scored_steering: list[tuple[int, dict[str, Any], list[str]]] = []
    for h in direct_human_turns:
        if h.get('is_mirror_dup'):
            continue
        clean = extract_clean_user_text(h['full_text'])
        if len(clean) < 8:
            continue
        score = 0
        matched_tags: list[str] = []
        for tag, wt, pat in STEERING_SIGNALS:
            if pat.search(clean):
                score += wt
                matched_tags.append(tag)
        if score >= 3:
            scored_steering.append((score, h, matched_tags))

    # Pick top 80 by score (tie-break chronologically), then present strictly chronologically
    scored_steering.sort(key=lambda x: (-x[0], x[1]['timestamp_ms'] or 0, x[1]['session_key'], x[1]['seq']))
    selected_steering = scored_steering[:80]
    selected_steering.sort(key=lambda x: (x[1]['timestamp_ms'] or 0, x[1]['session_key'], x[1]['seq']))

    steer_md_lines: list[str] = [
        f'# High-Signal Human Steering Windows — `{slug}`',
        '',
        f'Selected **{len(selected_steering)}** highest-signal direct human interventions (from {fmt_int(len(scored_steering))} candidate turns) with surrounding **both-sides context** (preceding and following agent turns + tool calls) to support Spec v2.1 Rule 5 credit attribution and `First effect` timing.',
        '',
    ]
    for idx, (score, h, tags) in enumerate(selected_steering, 1):
        sk = h['session_key']
        seq = h['seq']
        before_turns, after_turns = fetch_turn_context(lake, sk, seq, before=4, after=4)
        steer_md_lines.append(
            f'## Window {idx:02d} — {fmt_ts(h["timestamp"])} `[{sk}#{seq}]` (score={score}, {", ".join(tags)})'
        )
        steer_md_lines.append(
            f'- **Scope / Project:** `{h["scope"]}` · `{h["project_name"]}` · `{h["harness"]}` @ `{h["host"]}`'
        )
        if h['title']:
            steer_md_lines.append(f'- **Session Title:** {one_line(h["title"], 120)}')
        steer_md_lines.append('')

        steer_md_lines.append('### Before (preceding turns in session)')
        if before_turns:
            for bt in before_turns:
                steer_md_lines.append(
                    f"- **{fmt_ts(bt['timestamp'])}** `[{sk}#{bt['seq']}]` (`{bt['origin_kind']}` / `{bt['role']}`): {one_line(bt['text'], 380)}"
                )
                for tl in bt['tools']:
                    steer_md_lines.append(f'  - tool: `{tl}`')
        else:
            steer_md_lines.append('- *(Start of session — no prior turns in this session)*')
        steer_md_lines.append('')

        steer_md_lines.append(f'### Human Turn `[{sk}#{seq}]` (`origin_kind = \'human\'`)')
        clean_h = clip(extract_clean_user_text(h['full_text']), 1500)
        for line in clean_h.splitlines():
            steer_md_lines.append(f'> {line}')
        steer_md_lines.append('')

        steer_md_lines.append('### After / First Effect (following turns in session)')
        if after_turns:
            for at in after_turns:
                steer_md_lines.append(
                    f"- **{fmt_ts(at['timestamp'])}** `[{sk}#{at['seq']}]` (`{at['origin_kind']}` / `{at['role']}`): {one_line(at['text'], 380)}"
                )
                for tl in at['tools']:
                    steer_md_lines.append(f'  - tool: `{tl}`')
        else:
            steer_md_lines.append('- *(End of session — no subsequent turns in this session)*')
        steer_md_lines.append('')

    (out_dir / '05-steering-windows.md').write_text('\n'.join(steer_md_lines) + '\n', encoding='utf-8')

    # -----------------------------------------------------------------------
    # 9. Build manifest.json
    # -----------------------------------------------------------------------
    def serialize_buckets(bmap: dict[str, dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in sorted(bmap):
            b = bmap[k]
            out[k] = {
                'sessions': len(b['sessions']),
                'turns': b['turns'],
                'input_tokens': b['input_tokens'],
                'output_tokens': b['output_tokens'],
                'cache_read_tokens': b['cache_read_tokens'],
                'cache_write_tokens': b['cache_write_tokens'],
                'reasoning_tokens': b['reasoning_tokens'],
                'billed_output_tokens': b['billed_output_tokens'],
                'list_price_usd': round(b['list_price_usd'], 2),
                'estimated_usd': round(b['estimated_usd'], 2),
                'recorded_usd': round(b['recorded_usd'], 2),
            }
        return out

    started_dates = sorted(s['started_at'] for s in proj_sessions.values() if s['started_at'])
    ended_dates = sorted(s['ended_at'] for s in proj_sessions.values() if s['ended_at'])
    active_days = sorted({s['started_at'][:10] for s in proj_sessions.values() if s['started_at']})

    sess_by_project = Counter(s['project_name'] or 'unknown' for s in proj_sessions.values())
    sess_by_harness = Counter(s['harness'] for s in proj_sessions.values())
    sess_by_host = Counter(s['host'] for s in proj_sessions.values())
    sess_by_hh = Counter(f"{s['host']}/{s['harness']}" for s in proj_sessions.values())

    manifest: dict[str, Any] = {
        'schema_version': 'dossier-v1',
        'slug': slug,
        'query': {
            'projects': projects,
            'include_chief_query': include_chief_query,
            'chief_projects': chief_projects if include_chief_query else [],
        },
        'provenance': {
            'lake_db': str(lake_db),
            'lake_bytes': lake_stat.st_size,
            'lake_mtime_utc': lake_mtime_utc,
            'fts_db': str(fts_db) if fts_db else None,
            'fts_bytes': fts_stat.st_size if fts_stat else None,
            'fts_mtime_utc': fts_mtime_utc,
        },
        'date_range': {
            'first_started_at': started_dates[0] if started_dates else None,
            'last_ended_at': ended_dates[-1] if ended_dates else (started_dates[-1] if started_dates else None),
            'active_days': len(active_days),
        },
        'sessions': {
            'project_total': len(proj_sessions),
            'chief_matched_total': len(chief_sessions),
            'root_sessions': sum(1 for s in proj_sessions.values() if s['parent_session_key'] is None),
            'child_sessions': sum(1 for s in proj_sessions.values() if s['parent_session_key'] is not None),
            'by_project': dict(sorted(sess_by_project.items())),
            'by_harness': dict(sorted(sess_by_harness.items())),
            'by_host': dict(sorted(sess_by_host.items())),
            'by_host_harness': dict(sorted(sess_by_hh.items())),
        },
        'turns': {
            'project_total': sum(origin_counts_proj.values()),
            'by_origin_kind': {k: origin_counts_proj.get(k, 0) for k in ('human', 'relay', 'automation', 'agent', 'tool', 'unknown')},
            'human_subclasses': {
                'direct_typed_unique': sum(1 for h in direct_human_turns if not h.get('is_mirror_dup')),
                'direct_typed_total': len(direct_human_turns),
                'delegated_brief': len(delegated_human_turns),
                'injected_wrapper': len(injected_human_turns),
            },
            'chief_matched_by_origin_kind': dict(sorted(chief_origin_counts.items())),
            'census_totals': dict(sorted(census_totals.items())),
        },
        'tokens': {
            **total_tokens,
            'total_raw_tokens': (
                total_tokens['input_tokens']
                + total_tokens['output_tokens']
                + total_tokens['cache_read_tokens']
                + total_tokens['cache_write_tokens']
                + total_tokens['reasoning_tokens']
            ),
        },
        'costs': {
            'list_price_usd_total': round(cost_total_usd, 2),
            'list_price_usd_exact': round(cost_exact_usd, 2),
            'list_price_usd_estimated': round(cost_est_usd, 2),
            'recorded_cost_usd_total': round(recorded_cost_usd, 2),
            'opencode_claude_code_provider_usd': round(opencode_claude_provider_usd, 2),
            'by_host': serialize_buckets(by_host),
            'by_harness': serialize_buckets(by_harness),
            'by_host_harness': serialize_buckets(by_host_harness),
            'by_project': serialize_buckets(by_project),
            'by_phase': serialize_buckets(by_phase),
            'by_week': serialize_buckets(by_week),
            'by_model': serialize_buckets(by_model),
        },
        'artifacts': {
            'matched_total': len(artifacts),
            'rule_trace_hits': len(rule_events),
            'spec_revision_hits': len(spec_revisions),
        },
        'tools': {
            'invocations_total': tool_total,
            'errors_total': tool_errors_total,
            'unique_error_signatures': len(error_clusters),
        },
        'steering_windows': {
            'candidates_total': len(scored_steering),
            'emitted_count': len(selected_steering),
        },
        'files': [
            'manifest.json',
            '01-human-timeline.md',
            '02-artifacts-and-rules.md',
            '03-costs-and-spends.md',
            '04-errors-and-tools.md',
            '05-steering-windows.md',
        ],
    }

    (out_dir / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + '\n',
        encoding='utf-8',
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Build a deterministic Extraction Spec v2.1 dossier from session-lake.sqlite.')
    ap.add_argument('--name', required=True, help='Dossier slug (e.g. csv-import)')
    ap.add_argument('--projects', nargs='+', required=True, help='One or more sessions.project_name values')
    ap.add_argument('--include-chief-query', default=None, help='Optional FTS query for linked chief/coordination mentions')
    ap.add_argument('--chief-projects', nargs='+', default=[], help='Chief/coordination project_names to search')
    ap.add_argument('--out-dir', default=None, help='Output directory (default: <repo>/dossiers/<name>)')
    ap.add_argument('--lake-db', default=str(DEFAULT_LAKE_DB), help='Path to session-lake.sqlite (read-only)')
    ap.add_argument('--fts-db', default=str(DEFAULT_FTS_DB), help='Path to session-lake-fts.sqlite (read-only)')
    args = ap.parse_args(argv)
    if args.include_chief_query and not args.chief_projects:
        ap.error('--include-chief-query requires explicit --chief-projects')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_DOSSIERS_ROOT / args.name)
    lake_db = Path(args.lake_db)
    fts_db = Path(args.fts_db) if args.fts_db else None
    manifest = build_dossier(
        slug=args.name,
        projects=args.projects,
        include_chief_query=args.include_chief_query,
        chief_projects=args.chief_projects,
        out_dir=out_dir,
        lake_db=lake_db,
        fts_db=fts_db,
    )
    print(
        f"Built dossier '{args.name}' -> {out_dir}\n"
        f"  project_sessions={manifest['sessions']['project_total']:,}, "
        f"chief_matched={manifest['sessions']['chief_matched_total']:,}, "
        f"direct_human={manifest['turns']['human_subclasses']['direct_typed_unique']:,}, "
        f"list_price_usd=${manifest['costs']['list_price_usd_total']:,.2f}, "
        f"artifacts={manifest['artifacts']['matched_total']:,}, "
        f"steering_windows={manifest['steering_windows']['emitted_count']}"
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
