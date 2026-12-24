#!/usr/bin/env python3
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
import urllib.error
import urllib.parse
import urllib.request

from paths import default_fts_db, default_lake_db, default_llama_swap_url

DEFAULT_LAKE_DB = default_lake_db()
DEFAULT_FTS_DB = default_fts_db()

HL_START = '\x01'
HL_END = '\x02'

FTS_OPERATORS = {'AND', 'OR', 'NOT', 'NEAR'}
TOKEN_RE = re.compile(r'"[^"]*"|\S+')
SEARCH_MODES = ('auto', 'strict', 'relaxed')
DEFAULT_RERANK_MAX_CHARS = 6000
RELAXED_ANCHOR_DF_BUDGET = 60000
DEFAULT_LLAMA_SWAP_RERANK_URL = 'http://127.0.0.1:8780/v1/rerank'
DEFAULT_RERANK_MODEL = 'rerank'
RERANK_ABSTAIN_THRESHOLDS: dict[str, float] = {
    'rerank': 0.955,
    'rerank-qwen3-8b': 0.955,
    'rerank-zerank2-4b': 0.535,
}

STOPWORDS = {
    'a', 'an', 'the', 'did', 'does', 'do', 'was', 'were', 'is', 'are', 'be', 'been', 'being',
    'to', 'of', 'from', 'in', 'on', 'at', 'by', 'for', 'with', 'about', 'into', 'onto',
    'over', 'under', 'across', 'during', 'before', 'after', 'when', 'where', 'against',
    'between', 'through', 'why', 'what', 'which', 'who', 'how', 'should', 'must', 'can',
    'could', 'would', 'will', 'shall', 'may', 'might', 'it', 'its', 'this', 'that', 'these',
    'those', 'and', 'or', 'not', 'no', 'nor', 'but', 'if', 'then', 'else', 'so', 'as', 'than',
    'without', 'versus', 'vs', 'many', 'much', 'more', 'most', 'some', 'any', 'all',
    'there', 'here', 'only', 'just', 'also', 'instead', 'keep', 'has', 'have', 'had',
}

_STEMMER_CONN: sqlite3.Connection | None = None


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


# ---------------------------------------------------------------------------
# Read-only DB helpers
# ---------------------------------------------------------------------------

def open_readonly(path: Path, label: str) -> sqlite3.Connection:
    if not path.is_file():
        raise SystemExit(f'Error: {label} database not found: {path}')
    uri = path.resolve().as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA temp_store = MEMORY;')
    # Attach temp fts5vocab views on FTS databases before locking query_only=ON.
    # Main DB remains kernel/VFS-enforced read-only (?mode=ro).
    try:
        fts_tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('fts_blocks', 'fts_tools', 'fts_artifacts')"
            ).fetchall()
        }
        for tbl in fts_tables:
            conn.execute(f'CREATE VIRTUAL TABLE temp.vb_{tbl} USING fts5vocab(main, {tbl}, row);')
    except sqlite3.OperationalError:
        pass
    conn.execute('PRAGMA query_only = ON;')
    return conn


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
# FTS5 query preparation
# ---------------------------------------------------------------------------

def prepare_fts_query(raw: str, valid_columns: set[str]) -> str:
    """Convert user search string into safe FTS5 MATCH syntax.

    Preserves explicit phrases ("..."), boolean operators (AND/OR/NOT/NEAR),
    prefix wildcards (foo*), and valid column filters (col:term), while quoting
    tokens containing FTS5-special punctuation (-, ., /, :, +, etc.).
    """
    raw = raw.strip()
    if not raw:
        raise SystemExit('Error: search query must not be empty')

    # Balance unmatched double quotes gracefully.
    if raw.count('"') % 2 != 0:
        raw = raw.replace('"', '')

    tokens = TOKEN_RE.findall(raw)
    out: list[str] = []
    for tok in tokens:
        if tok.startswith('"') and tok.endswith('"') and len(tok) >= 2:
            out.append(tok)
            continue
        if tok in FTS_OPERATORS or tok.startswith('NEAR(') or tok in ('(', ')'):
            out.append(tok)
            continue
        # Valid explicit column filter like content:foo or error_text:"bar"
        if ':' in tok:
            col, rest = tok.split(':', 1)
            if col in valid_columns and rest:
                if rest.startswith('"') or re.fullmatch(r'[A-Za-z0-9_]+\*?', rest):
                    out.append(tok)
                else:
                    esc = rest.replace('"', '""')
                    out.append(f'{col}:"{esc}"')
                continue
        # Prefix wildcard like archive*
        if re.fullmatch(r'[A-Za-z0-9_]+\*', tok):
            out.append(tok)
            continue
        # Simple bare word
        if re.fullmatch(r'[A-Za-z0-9_]+', tok):
            out.append(tok)
            continue
        # Anything with hyphens, dots, slashes, colons, etc. -> phrase quote
        esc = tok.replace('"', '""')
        out.append(f'"{esc}"')
    return ' '.join(out)


def fallback_fts_query(raw: str) -> str:
    parts = [p.replace('"', '""') for p in raw.strip().split() if p.strip()]
    return ' '.join(f'"{p}"' for p in parts)


def has_explicit_fts_syntax(raw: str, valid_columns: set[str]) -> bool:
    """Return True if the user passed explicit FTS5 operators, quotes, wildcards, or column filters."""
    s = raw.strip()
    if not s:
        return False
    # Balanced double-quoted phrase
    if s.count('"') >= 2 and s.count('"') % 2 == 0:
        return True
    tokens = TOKEN_RE.findall(s)
    for tok in tokens:
        if tok in FTS_OPERATORS or tok.startswith('NEAR(') or tok in ('(', ')'):
            return True
        if re.fullmatch(r'[A-Za-z0-9_]+\*', tok):
            return True
        if ':' in tok:
            col, rest = tok.split(':', 1)
            if col in valid_columns and rest:
                return True
    return False


def _get_stemmer_conn() -> sqlite3.Connection:
    global _STEMMER_CONN
    if _STEMMER_CONN is None:
        conn = sqlite3.connect(':memory:')
        conn.execute("CREATE VIRTUAL TABLE q USING fts5(t, tokenize='porter unicode61')")
        conn.execute('CREATE VIRTUAL TABLE qv USING fts5vocab(q, row)')
        _STEMMER_CONN = conn
    return _STEMMER_CONN


def stem_query_words(raw: str) -> list[tuple[str, str]]:
    """Return deduplicated [(porter_stem, original_word), ...] for non-stopword alphanumeric tokens.

    Uses SQLite's own compiled `porter unicode61` tokenizer so stems match the FTS5 index exactly,
    while keeping original words to avoid double-stemming when emitted back into MATCH queries.
    """
    raw_words = [
        w for w in re.findall(r'[A-Za-z0-9]+', raw)
        if len(w) >= 2 and w.lower() not in STOPWORDS
    ]
    if not raw_words:
        return []
    seen_words: set[str] = set()
    unique_words: list[str] = []
    for w in raw_words:
        wl = w.lower()
        if wl not in seen_words:
            seen_words.add(wl)
            unique_words.append(w)

    try:
        mem = _get_stemmer_conn()
        seen_stems: set[str] = set()
        out: list[tuple[str, str]] = []
        for w in unique_words:
            mem.execute('DELETE FROM q')
            mem.execute('INSERT INTO q(t) VALUES (?)', (w,))
            rows = mem.execute('SELECT term FROM qv').fetchall()
            for r in rows:
                stem = str(r[0])
                if stem not in seen_stems:
                    seen_stems.add(stem)
                    out.append((stem, w))
        return out
    except sqlite3.OperationalError:
        return [(w.lower(), w) for w in unique_words]


def _lookup_term_dfs(fts: sqlite3.Connection, fts_table: str, stems: list[str]) -> dict[str, int] | None:
    if not stems:
        return {}
    vb_name = f'vb_{fts_table}'
    ph = ','.join('?' for _ in stems)
    sql = f'SELECT term, doc FROM temp.{vb_name} WHERE term IN ({ph})'
    try:
        rows = fts.execute(sql, stems).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}
    except sqlite3.OperationalError:
        # Attempt lazy creation for externally opened connections without query_only=ON.
        try:
            fts.execute(f'CREATE VIRTUAL TABLE IF NOT EXISTS temp.{vb_name} USING fts5vocab(main, {fts_table}, row);')
            rows = fts.execute(sql, stems).fetchall()
            return {str(r[0]): int(r[1]) for r in rows}
        except sqlite3.OperationalError:
            return None


def _quote_fts_word(word: str) -> str:
    esc = word.replace('"', '""')
    return f'"{esc}"'


def build_relaxed_queries(
    fts: sqlite3.Connection | None,
    fts_table: str,
    raw_query: str,
    *,
    project: str | None = None,
    max_anchors: int = 4,
    max_partners: int = 10,
    max_or_terms: int = 4,
    anchor_df_budget: int = RELAXED_ANCHOR_DF_BUDGET,
) -> tuple[str | None, str | None]:
    """Build fast selective relaxed FTS5 fallback queries: (quorum2_query, single_or_query).

    - Ranks stopword-filtered terms by ascending corpus document frequency via fts5vocab
      (falling back to lexical specificity heuristics if fts5vocab is unavailable).
    - Deprioritizes redundant project-name tokens when --project already filters project_name.
    - Emits original unstemmed words so FTS5 runs the Porter stemmer only once.
    - Quorum-2 requires >= 2 distinct query terms anchored on the rarest terms within a DF budget,
      avoiding giant single-term posting list scans while preserving >=90% shortlist recall.
    """
    stem_words = stem_query_words(raw_query)
    if not stem_words:
        return None, None

    proj_stems: set[str] = set()
    if project:
        proj_clean = project.replace('*', ' ')
        proj_stems = {s for s, _ in stem_query_words(proj_clean)}

    df_map: dict[str, int] | None = None
    if fts is not None:
        df_map = _lookup_term_dfs(fts, fts_table, [s for s, _ in stem_words])

    ranked: list[tuple[str, str, int | None]] = []
    if df_map is not None:
        present = [(s, w, df_map[s]) for s, w in stem_words if df_map.get(s, 0) > 0]
        non_proj = [item for item in present if item[0] not in proj_stems]
        pool = non_proj if len(non_proj) >= 2 else present
        pool.sort(key=lambda x: (x[2], -len(x[1])))
        ranked = pool
    else:
        non_proj = [(s, w, None) for s, w in stem_words if s not in proj_stems]
        pool = non_proj if len(non_proj) >= 2 else [(s, w, None) for s, w in stem_words]

        def _specificity_key(item: tuple[str, str, int | None]) -> tuple[int, int]:
            word = item[1]
            has_digit_or_upper = 0 if (any(ch.isdigit() for ch in word) or any(ch.isupper() for ch in word[1:])) else 1
            return (has_digit_or_upper, -len(word))

        pool.sort(key=_specificity_key)
        ranked = pool

    if not ranked:
        return None, None

    # Tier 2: Quorum-2 query (anchored on rarest terms, intersecting with up to max_partners terms)
    q2_query: str | None = None
    top_terms = ranked[:max_partners]
    if len(top_terms) >= 2:
        branches: list[str] = []
        cum_df = 0
        for i in range(min(max_anchors, len(top_terms) - 1)):
            _, anchor_w, df = top_terms[i]
            if df is not None:
                if i >= 2 and (cum_df + df > anchor_df_budget):
                    break
                cum_df += df
            partners = [_quote_fts_word(w) for _, w, _ in top_terms[i + 1:]]
            anchor_q = _quote_fts_word(anchor_w)
            if len(partners) == 1:
                branches.append(f'({anchor_q} AND {partners[0]})')
            else:
                branches.append(f"({anchor_q} AND ({' OR '.join(partners)}))")
        if branches:
            q2_query = ' OR '.join(branches)

    # Tier 3: Selective single-term OR (capped to top rarest terms within DF budget)
    or_terms: list[str] = []
    for i, (_, word, df) in enumerate(ranked[:max_or_terms]):
        if df is not None and i >= 2 and df > anchor_df_budget:
            break
        or_terms.append(_quote_fts_word(word))
    or_query = ' OR '.join(or_terms) if or_terms else None

    return q2_query, or_query


def execute_fts(conn: sqlite3.Connection, sql: str, fts_query: str, raw_query: str, extra_params: list[Any]) -> list[sqlite3.Row]:
    try:
        return conn.execute(sql, [fts_query, *extra_params]).fetchall()
    except sqlite3.OperationalError as exc:
        if 'fts5' in str(exc).lower() or 'syntax' in str(exc).lower():
            fb = fallback_fts_query(raw_query)
            return conn.execute(sql, [fb, *extra_params]).fetchall()
        raise


def project_filter_sql(col: str, project: str) -> tuple[str, str]:
    if '*' in project:
        return f'LOWER({col}) LIKE LOWER(?)', project.replace('*', '%')
    return f'LOWER({col}) = LOWER(?)', project


# ---------------------------------------------------------------------------
# Match-centered reranker windowing & optional HTTP reranker hook
# ---------------------------------------------------------------------------

def _extract_window_terms(query: str) -> list[tuple[str, float]]:
    """Extract weighted match terms (quoted phrases, code tokens, non-stopword terms) for windowing."""
    if not query or not query.strip():
        return []
    terms: list[tuple[str, float]] = []
    seen: set[str] = set()

    def _add(term: str, weight: float) -> None:
        key = term.lower().strip()
        if len(key) < 2 or key in STOPWORDS or key in seen:
            return
        seen.add(key)
        terms.append((key, weight))

    # 1. Explicit quoted phrases
    for m in re.finditer(r'"([^"]{2,})"', query):
        _add(m.group(1), 3.0)

    # 2. Compound code/path/flag tokens containing punctuation (e.g. test_shape.py, 0x294E90, 14.6KB)
    for tok in re.findall(r'[A-Za-z0-9_./:-]+', query):
        cleaned = tok.strip('.,;:?!()[]{}"\'')
        if len(cleaned) >= 3 and re.search(r'[._/:-]', cleaned):
            _add(cleaned, 2.0)

    # 3. Individual alphanumeric words + short stem prefixes for inflected forms
    for word in re.findall(r'[A-Za-z0-9]+', query):
        wl = word.lower()
        if len(wl) < 2 or wl in STOPWORDS:
            continue
        w_weight = 1.5 if (any(c.isdigit() for c in word) or any(c.isupper() for c in word[1:])) else 1.0
        _add(wl, w_weight)
        # Include simple prefix stem for longer words so e.g. masking/masked, tolls/toll, decompression/decompress match
        if len(wl) >= 6 and wl.isalpha():
            stem_prefix = wl[:-2] if wl.endswith(('ed', 'es', 'er', 'ly')) else (wl[:-3] if wl.endswith('ing') else wl[:-1])
            if len(stem_prefix) >= 4 and stem_prefix not in seen:
                seen.add(stem_prefix)
                terms.append((stem_prefix, 0.7))

    # Sort longest first so regex alternation prefers full tokens over prefixes
    terms.sort(key=lambda x: (-len(x[0]), -x[1]))
    return terms


def _snap_start(text: str, pos: int, min_pos: int, max_pos: int) -> int:
    if pos <= min_pos:
        return min_pos
    # Prefer snapping backward slightly to a newline, then whitespace
    lo = max(min_pos, pos - 80)
    nl = text.rfind('\n', lo, pos + 1)
    if nl != -1 and nl + 1 <= max_pos:
        return nl + 1
    sp = text.rfind(' ', lo, pos + 1)
    if sp != -1 and sp + 1 <= max_pos:
        return sp + 1
    return pos


def _snap_end(text: str, pos: int, min_pos: int, max_pos: int) -> int:
    if pos >= max_pos:
        return max_pos
    lo = max(min_pos, pos - 80)
    nl = text.rfind('\n', lo, pos + 1)
    if nl != -1 and nl > min_pos:
        return nl
    sp = text.rfind(' ', lo, pos + 1)
    if sp != -1 and sp > min_pos:
        return sp
    return pos


def extract_match_window(text: str, query: str, max_chars: int = DEFAULT_RERANK_MAX_CHARS) -> str:
    """Extract a match-centered window (with optional short head context) up to max_chars.

    Preserves full text unchanged when len(text) <= max_chars. For longer documents, finds the
    window covering the highest number of distinct query terms (breaking ties by weighted match
    density, then earliest position), prepending a brief document header when the match occurs
    deep inside the text. Falls back to head + tail when no literal query terms appear.
    """
    if not text:
        return ''
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    terms = _extract_window_terms(query)
    hits: list[tuple[int, int, int, float]] = []  # (start, end, term_idx, weight)
    if terms:
        term_to_idx = {t: i for i, (t, _) in enumerate(terms)}
        term_weights = [w for _, w in terms]
        pattern = re.compile('|'.join(re.escape(t) for t, _ in terms), re.IGNORECASE)
        for m in pattern.finditer(text):
            matched = m.group(0).lower()
            idx = term_to_idx.get(matched)
            if idx is not None:
                hits.append((m.start(), m.end(), idx, term_weights[idx]))

    if not hits:
        # Head + tail fallback preserves both preamble and trailing tracebacks/conclusions
        sep = '\n... [omitted] ...\n'
        if max_chars <= len(sep) + 40:
            return text[:max_chars]
        avail = max_chars - len(sep)
        head_len = int(avail * 0.65)
        tail_len = avail - head_len
        head = text[:_snap_end(text, head_len, max(1, head_len // 2), head_len)]
        tail_start = _snap_start(text, len(text) - tail_len, len(text) - tail_len, len(text))
        tail = text[tail_start:]
        res = f'{head}{sep}{tail}'
        return res[:max_chars]

    head_budget = min(600, max_chars // 6) if max_chars >= 800 else 0
    sep_reserve = 48 if head_budget > 0 else 0
    tail_reserve = 36
    win_budget = max(120, max_chars - head_budget - sep_reserve - tail_reserve)

    # O(M) two-pointer scan for the highest-scoring cluster fitting inside win_budget
    term_counts: dict[int, int] = defaultdict(int)
    distinct = 0
    weight_sum = 0.0
    best_score: tuple[int, float, int] = (-1, -1.0, 0)
    best_span: tuple[int, int] = (hits[0][0], hits[0][1])

    left = 0
    for right, (r_start, r_end, r_tid, r_wt) in enumerate(hits):
        if term_counts[r_tid] == 0:
            distinct += 1
        term_counts[r_tid] += 1
        # Diminishing weight for repeated hits of the same term inside one window
        if term_counts[r_tid] <= 3:
            weight_sum += r_wt

        while left < right and (r_end - hits[left][0]) > win_budget:
            _, _, l_tid, l_wt = hits[left]
            if term_counts[l_tid] <= 3:
                weight_sum -= l_wt
            term_counts[l_tid] -= 1
            if term_counts[l_tid] == 0:
                distinct -= 1
            left += 1

        score = (distinct, round(weight_sum, 3), -hits[left][0])
        if score > best_score:
            best_score = score
            best_span = (hits[left][0], r_end)

    cluster_start, cluster_end = best_span
    cluster_mid = (cluster_start + cluster_end) // 2

    # If the best cluster is near the start of the document, emit one contiguous head window.
    if head_budget == 0 or cluster_start <= head_budget + 200:
        trunc_suffix = '\n... [truncated]'
        body_limit = max(1, max_chars - len(trunc_suffix))
        end_pos = _snap_end(text, body_limit, max(1, body_limit // 2), body_limit)
        if end_pos >= len(text):
            return text[:max_chars]
        return text[:end_pos] + trunc_suffix

    # Deep match: prepend short document head + match-centered window around the cluster
    head_end = _snap_end(text, head_budget, max(1, head_budget // 2), head_budget)
    head_str = text[:head_end]

    win_start = max(head_end, cluster_mid - win_budget // 2)
    win_start = min(win_start, cluster_start)
    if win_start + win_budget > len(text):
        win_start = max(head_end, len(text) - win_budget)
    win_start = _snap_start(text, win_start, head_end, cluster_start)

    skipped = win_start - head_end
    if skipped <= 120:
        trunc_suffix = '\n... [truncated]'
        body_limit = max(1, max_chars - len(trunc_suffix))
        end_pos = _snap_end(text, body_limit, max(1, body_limit // 2), body_limit)
        return text[:end_pos] + trunc_suffix

    sep = f'\n... [skipped {skipped:,} chars] ...\n'
    trunc_suffix = '\n... [truncated]'
    rem_budget = max_chars - len(head_str) - len(sep)
    if win_start + rem_budget < len(text):
        body_budget = max(1, rem_budget - len(trunc_suffix))
        win_end = _snap_end(text, min(len(text), win_start + body_budget), min(len(text), cluster_end), min(len(text), win_start + body_budget))
        win_str = text[win_start:win_end] + trunc_suffix
    else:
        win_end = min(len(text), win_start + rem_budget)
        win_str = text[win_start:win_end]

    out = f'{head_str}{sep}{win_str}'
    return out[:max_chars]


def build_rerank_doc(
    item: dict[str, Any],
    query: str = '',
    max_chars: int = DEFAULT_RERANK_MAX_CHARS,
) -> str:
    scope = item['scope']
    if scope == 'blocks':
        header = f"[{item.get('project_name') or '-'}] ({item['harness']}/{item['block_kind']}/{item['origin_kind']})"
        raw_body = item.get('content_preview') or item.get('snippet') or ''
        body_budget = max(200, max_chars - len(header) - 1) if max_chars > 0 else 0
        body = extract_match_window(raw_body, query, max_chars=body_budget)
        return f'{header}\n{body}'
    if scope in ('tools', 'errors'):
        header = f"[{item.get('project_name') or '-'}] ({item['harness']}) tool={item['tool_name']} status={item['status']}"
        parts = [header]
        args_txt = item.get('arguments_preview') or ''
        err_txt = item.get('error_preview') or ''
        out_txt = item.get('output_preview') or ''

        rem = max(300, max_chars - len(header) - 1) if max_chars > 0 else 0
        if rem == 0:
            if args_txt:
                parts.append('args: ' + args_txt)
            if err_txt:
                parts.append('error: ' + err_txt)
            if out_txt:
                parts.append('output: ' + out_txt)
            return '\n'.join(parts)

        # Dynamically allocate budget across present tool fields so error/output tracebacks get ample space.
        args_budget = 0
        if args_txt:
            args_cap = max(400, rem // 4) if (err_txt or out_txt) else rem
            args_budget = min(len(args_txt), args_cap)
            rem = max(120, rem - args_budget - 8)

        if err_txt and out_txt:
            err_cap = int(rem * 0.55)
            out_cap = rem - err_cap
            if len(err_txt) < err_cap:
                out_cap += (err_cap - len(err_txt))
                err_cap = len(err_txt)
            elif len(out_txt) < out_cap:
                err_cap += (out_cap - len(out_txt))
                out_cap = len(out_txt)
            err_budget, out_budget = max(100, err_cap - 8), max(100, out_cap - 10)
        elif err_txt:
            err_budget, out_budget = max(100, rem - 8), 0
        elif out_txt:
            err_budget, out_budget = 0, max(100, rem - 10)
        else:
            err_budget = out_budget = 0

        if args_txt:
            parts.append('args: ' + extract_match_window(args_txt, query, max_chars=args_budget))
        if err_txt:
            parts.append('error: ' + extract_match_window(err_txt, query, max_chars=err_budget))
        if out_txt:
            parts.append('output: ' + extract_match_window(out_txt, query, max_chars=out_budget))
        return '\n'.join(parts)
    # artifacts
    header = f"[{item['harness']}/{item['artifact_kind']}] {item['name']} ({item.get('relative_path') or ''})"
    raw_body = item.get('content_preview') or item.get('snippet') or ''
    body_budget = max(200, max_chars - len(header) - 1) if max_chars > 0 else 0
    body = extract_match_window(raw_body, query, max_chars=body_budget)
    return f'{header}\n{body}'


def post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def resolve_abstain_threshold(
    rerank_model: str | None,
    min_score: float | None,
    abstain: bool,
) -> float | None:
    """Resolve the active rerank abstention cutoff (explicit --min-score wins over --abstain preset)."""
    if min_score is not None:
        return float(min_score)
    if not abstain:
        return None
    key = (rerank_model or DEFAULT_RERANK_MODEL).strip().lower()
    if key in RERANK_ABSTAIN_THRESHOLDS:
        return RERANK_ABSTAIN_THRESHOLDS[key]
    print(
        f'Warning: --abstain has no calibrated cutoff for model {key!r} '
        f'(calibrated presets: {", ".join(sorted(RERANK_ABSTAIN_THRESHOLDS))}); returning unfiltered results.',
        file=sys.stderr,
    )
    return None


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    rerank_url: str,
    rerank_model: str | None,
    limit: int,
    rerank_max_chars: int = DEFAULT_RERANK_MAX_CHARS,
    min_score: float | None = None,
    strict_guard: bool = True,
    fallback_on_error: bool = True,
    meta_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if meta_out is not None:
        meta_out.update({
            'rerank_fallback': False,
            'abstained': False,
            'min_score': min_score,
            'filtered_below_threshold': 0,
            'top_rerank_score': None,
        })
    if not candidates:
        return []

    parsed = urllib.parse.urlparse(rerank_url)
    path = parsed.path.rstrip('/')
    if path.endswith('/rerank') or path.endswith('/v1/rerank'):
        urls_to_try = [rerank_url]
    else:
        base = rerank_url.rstrip('/')
        urls_to_try = [f'{base}/v1/rerank', f'{base}/rerank']

    docs = [build_rerank_doc(c, query=query, max_chars=rerank_max_chars) for c in candidates]
    payload: dict[str, Any] = {
        'query': query,
        'documents': docs,
        'top_n': len(docs),
    }
    if rerank_model:
        payload['model'] = rerank_model

    resp_data: Any = None
    last_err: Exception | None = None
    for url in urls_to_try:
        try:
            resp_data = post_json(url, payload)
            break
        except urllib.error.HTTPError as e:
            body = ''
            try:
                body = e.read().decode('utf-8', errors='replace')
            except Exception:
                pass
            if e.code == 404 and len(urls_to_try) > 1:
                last_err = e
                continue
            # Auto-fallback for HuggingFace TEI (/rerank expects "texts" instead of "documents")
            if e.code in (400, 422) and 'texts' in body.lower():
                tei_payload: dict[str, Any] = {'query': query, 'texts': docs}
                if rerank_model:
                    tei_payload['model'] = rerank_model
                resp_data = post_json(url, tei_payload)
                break
            if fallback_on_error:
                print(
                    f'Warning: reranker POST {url} failed (HTTP {e.code}); falling back to BM25 order.',
                    file=sys.stderr,
                )
                if meta_out is not None:
                    meta_out['rerank_fallback'] = True
                return candidates[:limit]
            raise SystemExit(f'Error: reranker POST {url} failed (HTTP {e.code}): {body[:300]}')
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if fallback_on_error:
                reason = getattr(e, 'reason', str(e))
                print(
                    f'Warning: reranker unreachable at {url} ({reason}); falling back to BM25 order.',
                    file=sys.stderr,
                )
                if meta_out is not None:
                    meta_out['rerank_fallback'] = True
                return candidates[:limit]
            raise SystemExit(f'Error: could not reach reranker at {url}: {getattr(e, "reason", e)}')

    if resp_data is None:
        if fallback_on_error:
            print(f'Warning: reranker request failed ({last_err}); falling back to BM25 order.', file=sys.stderr)
            if meta_out is not None:
                meta_out['rerank_fallback'] = True
            return candidates[:limit]
        raise SystemExit(f'Error: reranker request failed: {last_err}')

    # Parse Cohere/llama.cpp/vLLM {"results": [{"index": i, "relevance_score": s}]}
    # or TEI [{"index": i, "score": s}]
    items = resp_data.get('results') if isinstance(resp_data, dict) else resp_data
    if not isinstance(items, list):
        raise SystemExit(f'Error: unexpected reranker response format: {str(resp_data)[:200]}')

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for entry in items:
        if not isinstance(entry, dict) or 'index' not in entry:
            continue
        idx = int(entry['index'])
        if 0 <= idx < len(candidates):
            score = float(entry.get('relevance_score', entry.get('score', 0.0)))
            cand = dict(candidates[idx])
            cand['rerank_score'] = round(score, 6)
            scored.append((score, idx, cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_score = scored[0][0] if scored else None
    if meta_out is not None and top_score is not None:
        meta_out['top_rerank_score'] = round(top_score, 6)

    # When strict_guard is enabled, verbatim STRICT lexical hits (all query tokens matched)
    # stay protected from relaxed-mode demotion and false abstention, while RELAXED hits are
    # ordered by rerank_score and gated strictly by min_score for calibrated decoy abstention.
    if strict_guard and any(c.get('lexical_tier') == 'strict' for _, _, c in scored):
        strict_items = sorted(
            [(bm25_idx, score, cand) for score, bm25_idx, cand in scored if cand.get('lexical_tier') == 'strict'],
            key=lambda x: x[0],
        )
        relaxed_items = [cand for _, _, cand in scored if cand.get('lexical_tier') != 'strict']
        if min_score is not None:
            relaxed_kept = [c for c in relaxed_items if c.get('rerank_score', float('-inf')) >= min_score]
            filtered_n = len(relaxed_items) - len(relaxed_kept)
            ordered = [c for _, _, c in strict_items] + relaxed_kept
            if meta_out is not None:
                meta_out['filtered_below_threshold'] = filtered_n
                meta_out['abstained'] = len(ordered) == 0 and len(scored) > 0
            return ordered[:limit]
        ordered = [c for _, _, c in strict_items] + relaxed_items
        return ordered[:limit]

    ordered = [c for _, _, c in scored]
    if min_score is not None:
        kept = [c for c in ordered if c.get('rerank_score', float('-inf')) >= min_score]
        filtered_n = len(ordered) - len(kept)
        if meta_out is not None:
            meta_out['filtered_below_threshold'] = filtered_n
            meta_out['abstained'] = len(kept) == 0 and len(ordered) > 0
        return kept[:limit]

    return ordered[:limit]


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

def _execute_tiered_fts(
    fts: sqlite3.Connection,
    *,
    fts_table: str,
    sql: str,
    raw_query: str,
    valid_columns: set[str],
    extra_params: list[Any],
    id_col: str,
    limit: int,
    mode: str = 'auto',
    project: str | None = None,
    allowed_ids: set[int] | None = None,
    tier_map: dict[Any, str] | None = None,
) -> list[sqlite3.Row]:
    """Run tiered FTS5 search: STRICT -> Quorum-2 -> selective single-term OR.

    - mode='strict': STRICT only (implicit AND across query tokens).
    - mode='auto': explicit FTS5 operators/phrases/wildcards run STRICT verbatim;
      plain-text queries run STRICT first and fall back to fast RELAXED if < limit hits,
      merging & deduplicating STRICT hits first, then RELAXED hits by BM25 score.
    - mode='relaxed': fast selective RELAXED directly (Quorum-2 -> selective OR).
    """
    if mode not in SEARCH_MODES:
        raise ValueError(f'Unknown search mode: {mode!r} (expected one of {SEARCH_MODES})')

    explicit_fts = has_explicit_fts_syntax(raw_query, valid_columns)
    strict_q = prepare_fts_query(raw_query, valid_columns)

    merged: list[sqlite3.Row] = []
    seen: set[Any] = set()

    def _absorb(rows: list[sqlite3.Row], tier: str) -> None:
        for r in rows:
            rid = r[id_col]
            if allowed_ids is not None and int(rid) not in allowed_ids:
                continue
            if rid in seen:
                continue
            seen.add(rid)
            if tier_map is not None:
                tier_map[rid] = tier
            merged.append(r)
            if len(merged) >= limit:
                break

    if mode == 'strict' or (mode == 'auto' and explicit_fts):
        _absorb(execute_fts(fts, sql, strict_q, raw_query, extra_params), 'strict')
        return merged

    if mode == 'auto':
        _absorb(execute_fts(fts, sql, strict_q, raw_query, extra_params), 'strict')
        if len(merged) >= limit:
            return merged

    q2_q, or_q = build_relaxed_queries(fts, fts_table, raw_query, project=project)
    if q2_q and q2_q != strict_q:
        _absorb(execute_fts(fts, sql, q2_q, raw_query, extra_params), 'relaxed')
        if len(merged) >= limit:
            return merged

    or_trigger = min(limit, 3)
    if len(merged) < or_trigger and or_q and or_q != strict_q and or_q != q2_q:
        _absorb(execute_fts(fts, sql, or_q, raw_query, extra_params), 'relaxed')

    return merged


def search_blocks(
    fts: sqlite3.Connection,
    raw_query: str,
    *,
    project: str | None,
    harness: str | None,
    origin: str | None,
    kind: str | None,
    limit: int,
    include_preview: bool,
    mode: str = 'auto',
) -> list[dict[str, Any]]:
    where = ['fts_blocks MATCH ?']
    params: list[Any] = []
    if project:
        cond, val = project_filter_sql('project_name', project)
        where.append(cond)
        params.append(val)
    if harness:
        where.append('LOWER(harness) = LOWER(?)')
        params.append(harness)
    if origin:
        where.append('LOWER(origin_kind) = LOWER(?)')
        params.append(origin)
    if kind:
        where.append('LOWER(block_kind) = LOWER(?)')
        params.append(kind)
    params.append(limit)

    preview_col = ', content AS content_preview' if include_preview else ''
    sql = f"""
        SELECT
            rowid AS block_id,
            session_key,
            harness,
            host,
            project_name,
            role,
            origin_kind,
            block_kind,
            turn_seq,
            started_at,
            bm25(fts_blocks) AS bm25_score,
            snippet(fts_blocks, 9, '{HL_START}', '{HL_END}', ' ... ', 32) AS snippet
            {preview_col}
        FROM fts_blocks
        WHERE {' AND '.join(where)}
        ORDER BY bm25_score
        LIMIT ?
    """
    tier_map: dict[Any, str] = {}
    rows = _execute_tiered_fts(
        fts,
        fts_table='fts_blocks',
        sql=sql,
        raw_query=raw_query,
        valid_columns={'content'},
        extra_params=params,
        id_col='block_id',
        limit=limit,
        mode=mode,
        project=project,
        tier_map=tier_map,
    )
    out = []
    for r in rows:
        d = {
            'scope': 'blocks',
            'block_id': r['block_id'],
            'session_key': r['session_key'],
            'harness': r['harness'],
            'host': r['host'],
            'project_name': r['project_name'] or None,
            'role': r['role'],
            'origin_kind': r['origin_kind'],
            'block_kind': r['block_kind'],
            'turn_seq': r['turn_seq'],
            'started_at': r['started_at'],
            'bm25_score': round(float(r['bm25_score']), 4),
            'lexical_tier': tier_map.get(r['block_id'], 'relaxed'),
            'snippet': r['snippet'] or '',
        }
        if include_preview:
            d['content_preview'] = r['content_preview'] or ''
        out.append(d)
    return out


def search_tools(
    fts: sqlite3.Connection,
    raw_query: str,
    *,
    errors_only: bool,
    project: str | None,
    harness: str | None,
    limit: int,
    include_preview: bool,
    mode: str = 'auto',
) -> list[dict[str, Any]]:
    where = ['fts_tools MATCH ?']
    params: list[Any] = []
    if errors_only:
        where.append("(is_error = 1 OR status = 'error')")
    if project:
        cond, val = project_filter_sql('project_name', project)
        where.append(cond)
        params.append(val)
    if harness:
        where.append('LOWER(harness) = LOWER(?)')
        params.append(harness)
    params.append(limit)

    preview_cols = (
        ', arguments_text AS arguments_preview'
        ', output_text AS output_preview'
        ', error_text AS error_preview'
        if include_preview else ''
    )
    sql = f"""
        SELECT
            rowid AS invocation_id,
            session_key,
            harness,
            host,
            project_name,
            tool_name,
            canonical_tool,
            is_error,
            status,
            bm25(fts_tools, 0, 0, 0, 0, 3.0, 0, 0, 0, 2.0, 1.0, 3.0) AS bm25_score,
            snippet(fts_tools, -1, '{HL_START}', '{HL_END}', ' ... ', 32) AS snippet
            {preview_cols}
        FROM fts_tools
        WHERE {' AND '.join(where)}
        ORDER BY bm25_score
        LIMIT ?
    """
    tier_map: dict[Any, str] = {}
    rows = _execute_tiered_fts(
        fts,
        fts_table='fts_tools',
        sql=sql,
        raw_query=raw_query,
        valid_columns={'tool_name', 'arguments_text', 'output_text', 'error_text'},
        extra_params=params,
        id_col='invocation_id',
        limit=limit,
        mode=mode,
        project=project,
        tier_map=tier_map,
    )
    out = []
    for r in rows:
        d = {
            'scope': 'errors' if errors_only else 'tools',
            'invocation_id': r['invocation_id'],
            'session_key': r['session_key'],
            'harness': r['harness'],
            'host': r['host'],
            'project_name': r['project_name'] or None,
            'tool_name': r['tool_name'],
            'canonical_tool': r['canonical_tool'],
            'is_error': int(r['is_error']),
            'status': r['status'],
            'bm25_score': round(float(r['bm25_score']), 4),
            'lexical_tier': tier_map.get(r['invocation_id'], 'relaxed'),
            'snippet': r['snippet'] or '',
        }
        if include_preview:
            d['arguments_preview'] = r['arguments_preview'] or ''
            d['output_preview'] = r['output_preview'] or ''
            d['error_preview'] = r['error_preview'] or ''
        out.append(d)
    return out


def search_artifacts(
    fts: sqlite3.Connection,
    raw_query: str,
    *,
    lake_db: Path | None,
    project: str | None,
    harness: str | None,
    artifact_kind: str | None,
    limit: int,
    include_preview: bool,
    mode: str = 'auto',
) -> list[dict[str, Any]]:
    where = ['fts_artifacts MATCH ?']
    params: list[Any] = []
    if harness:
        where.append('LOWER(harness) = LOWER(?)')
        params.append(harness)
    if artifact_kind:
        where.append('LOWER(artifact_kind) = LOWER(?)')
        params.append(artifact_kind)

    allowed_ids: set[int] | None = None
    if project:
        if lake_db and lake_db.is_file():
            lake = open_readonly(lake_db, 'session-lake')
            try:
                cond, val = project_filter_sql('project_name', project)
                id_rows = lake.execute(
                    f'SELECT artifact_id FROM harness_artifacts WHERE {cond} OR LOWER(relative_path) LIKE LOWER(?)',
                    (val, f'%{project.replace("*", "%")}%'),
                ).fetchall()
                allowed_ids = {int(r[0]) for r in id_rows}
            finally:
                lake.close()
            if not allowed_ids:
                return []
        else:
            where.append('LOWER(relative_path) LIKE LOWER(?)')
            params.append(f'%{project.replace("*", "%")}%')

    fetch_limit = max(limit * 5, 200) if allowed_ids is not None else limit
    params.append(fetch_limit)

    preview_col = ', content_text AS content_preview' if include_preview else ''
    sql = f"""
        SELECT
            artifact_id,
            harness,
            host,
            artifact_kind,
            name,
            relative_path,
            session_key,
            bm25(fts_artifacts, 0, 0, 0, 0, 4.0, 2.0, 0, 1.0) AS bm25_score,
            snippet(fts_artifacts, -1, '{HL_START}', '{HL_END}', ' ... ', 36) AS snippet
            {preview_col}
        FROM fts_artifacts
        WHERE {' AND '.join(where)}
        ORDER BY bm25_score
        LIMIT ?
    """
    tier_map: dict[Any, str] = {}
    rows = _execute_tiered_fts(
        fts,
        fts_table='fts_artifacts',
        sql=sql,
        raw_query=raw_query,
        valid_columns={'name', 'relative_path', 'content_text'},
        extra_params=params,
        id_col='artifact_id',
        limit=limit,
        mode=mode,
        project=project,
        allowed_ids=allowed_ids,
        tier_map=tier_map,
    )
    out = []
    for r in rows:
        aid = int(r['artifact_id'])
        d = {
            'scope': 'artifacts',
            'artifact_id': aid,
            'harness': r['harness'],
            'host': r['host'],
            'artifact_kind': r['artifact_kind'],
            'name': r['name'],
            'relative_path': r['relative_path'] or None,
            'session_key': r['session_key'] or None,
            'bm25_score': round(float(r['bm25_score']), 4),
            'lexical_tier': tier_map.get(r['artifact_id'], 'relaxed'),
            'snippet': r['snippet'] or '',
        }
        if include_preview:
            d['content_preview'] = r['content_preview'] or ''
        out.append(d)
    return out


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
        description='Search and inspect the unified cross-harness session lake (read-only).',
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
