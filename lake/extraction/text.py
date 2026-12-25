"""Speaker attribution and text handling shared by workloads and project dossiers."""
from __future__ import annotations

import re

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
    '<system-update',
    '<system-reminder',
    '<task-notification',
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


def fmt_ts(ts: str | None) -> str:
    if not ts:
        return 'unknown'
    return ts[:19].replace('T', ' ') + 'Z'


def clip(text: str | None, limit: int = 1200) -> str:
    if not text:
        return ''
    s = text.strip()
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + f' ... [+{len(s) - limit:,} chars]'


def one_line(text: str | None, limit: int = 200) -> str:
    return line_preview(text, limit)[0]


def line_preview(text: str | None, limit: int) -> tuple[str, bool]:
    """Return a single line and whether any non-whitespace content was cut."""
    s = re.sub(r'\s+', ' ', text or '').strip()
    if len(s) <= limit:
        return s, False
    return s[:limit - 1].rstrip() + '…', True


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


def strip_outer_fence(text: str) -> str:
    s = text.strip()
    if s.startswith('```'):
        s = re.sub(r'^```[a-zA-Z0-9_-]*\n', '', s)
        s = re.sub(r'\n```$', '', s)
    return s.strip()
