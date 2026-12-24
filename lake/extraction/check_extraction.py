#!/usr/bin/env python3
"""Deterministic Citation, Quote, Attribution, Budget & Arithmetic Verifier (Extraction Spec v2.1).

Verifies any Extraction Spec v2.1 Markdown document produced from a session-lake dossier:
  1. Citation existence: parses all [session_key#seq] (and optional :block_id) citations
     and verifies every session, turn, and optional block exists in session-lake.sqlite
     (opened strictly read-only: mode=ro + PRAGMA query_only=ON).
  2. Quote grounding: verifies quoted strings ("...", “...”, and > ... blockquotes)
     adjacent to citations actually appear in that cited session/turn (exact or
     normalized whitespace/quote substring match; supports '...' ellipsis segments).
  3. Human-attribution integrity: flags any quote in user-credited sections/fields
     (Steering: When / User said / user-credited First proposed by / prose;
      What the User Did) whose cited turn has origin_kind != 'human'.
  4. Spec v2.1 structure & word budgets: total word cap (3000 + 1000*(phases-1)),
     section caps (In short <= 150, What the user did <= 500, Retro <= 700,
     Project note <= 400), item caps (S<=10, L<=8, B<=8), required fields,
     First effect <= 10 min gap, repeated 6+-word quotes <= 2 places, Home/Scope rules.
  5. Deterministic arithmetic gate: checks reported project session, list-price USD,
     and token summary figures against manifest.json.

Exit code: 0 on PASS, 1 on FAIL, 2 on usage error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

from lake.paths import default_lake_db

DEFAULT_LAKE_DB = default_lake_db()

KINDS = {'pivot', 'method', 'oracle', 'scope', 'stop', 'unblock', 'quality-bar', 'priority', 'reset'}
FIELDS: dict[str, list[Any]] = {
    'S': ['When', 'User said', 'First proposed by', 'First effect', 'Before', 'Kind', 'After',
          'Could an agent have done it'],
    'L': ['When', ('Do', 'Watch for'), 'Instead of', 'Default', 'Non-obvious fact', 'Because', 'Check', 'Scope',
          'Home'],
    'K': ['When to use', 'Inputs', 'Steps', 'Tools', 'Verify', 'Pitfalls', 'Occurrences', 'Test scenario'],
    'Y': ['Pattern', 'Occurrences', 'Cost', 'Status', 'Fix', 'Rule'],
    'B': ['Task', 'Inputs', 'Check', 'Result'],
}
MAX_ITEMS = {'S': 10, 'L': 8, 'B': 8}
HOMES = ('project note', 'facts lookup', 'skill', 'lead playbook', 'systemic issue', 'caveat')
SECTIONS: list[tuple[str, int | None]] = [
    ('in short', 150),
    ('steering', None),
    ('what the user did', 500),
    ('retro', 700),
    ('lessons', None),
    ('skill', None),
    ('systemic', None),
    ('project note', 400),
    ('benchmark', None),
]
SOURCES_HEADINGS = ['census', 'harness', 'rules and limits', 'cost', 'keep whole']
FIRST_EFFECT_MAX_MIN = 10
REPEAT_MIN_WORDS = 6
REPEAT_MAX_PLACES = 2

DATETIME_RE = re.compile(r'(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?')
TIME_RE = re.compile(r'\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b')
QUOTE_RE = re.compile(r'["“]([^"“”\n]{4,}?)["”]')
LONG_QUOTE_RE = re.compile(r'["“]([^"“”\n]{12,}?)["”]')

# Matches [harness:host:native_id#seq] or [harness:host:native_id#seq:block_id]
# Allows backtick-wrapped citations too since regex matches the [...] inside.
CITATION_RE = re.compile(
    r'\[([a-z0-9_-]+:[a-z0-9_.-]+:[^\]#\s`]+)#(\d+)(?::(\d+))?\]'
)

# Fields inside Steering events where an agent/tool turn citation is expected/allowed
AGENT_ALLOWED_STEERING_FIELDS = frozenset({'first effect', 'before', 'after', 'could an agent have done it'})
USER_REQUIRED_STEERING_FIELDS = frozenset({'when', 'user said'})


def open_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f'Database not found: {db_path}')
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA query_only = ON')
    return con


def words(text: str) -> int:
    """Words outside fenced code blocks; list markers, table pipes and rules don't count."""
    cleaned = re.sub(r'```.*?```', ' ', text, flags=re.S)
    return sum(1 for t in re.findall(r'\S+', cleaned) if re.search(r'[A-Za-z0-9]', t))


def norm_text(s: str) -> str:
    s = s.replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2014', '-').replace('\u2013', '-')
    return re.sub(r'\s+', ' ', s).strip().lower()


def strip_md_inline(s: str) -> str:
    s = re.sub(r'\*\*([^*]+)\*\*', r'\1', s)
    s = re.sub(r'__([^_]+)__', r'\1', s)
    s = re.sub(r'`([^`]+)`', r'\1', s)
    return s


def quote_matches_source(quote: str, source_text: str) -> bool:
    """Exact or normalized-whitespace/punctuation substring match, supporting '...' ellipsis."""
    if not quote or not source_text:
        return False
    if quote in source_text:
        return True
    nq = norm_text(strip_md_inline(quote))
    ns = norm_text(strip_md_inline(source_text))
    if not nq:
        return False
    if nq in ns:
        return True
    # Support ellipsis splits ("... " or "…")
    parts = [p.strip() for p in re.split(r'\.\.\.|…', nq) if len(p.strip()) >= 4]
    if len(parts) >= 2:
        pos = 0
        for p in parts:
            idx = ns.find(p, pos)
            if idx == -1:
                return False
            pos = idx + len(p)
        return True
    return False


def field_value(body: str, name: str) -> str | None:
    pat = re.compile(r'^\s*[-*]\s*\*\*' + re.escape(name) + r'[^*]*?:?\*\*:?\s*(.*)$', re.I)
    lines = body.split('\n')
    for i, line in enumerate(lines):
        m = pat.match(line)
        if not m:
            continue
        indent = len(line) - len(line.lstrip())
        parts = [m.group(1).strip()]
        for nxt in lines[i + 1:]:
            if not nxt.strip():
                continue
            if len(nxt) - len(nxt.lstrip()) <= indent:
                break
            parts.append(nxt.strip())
        return ' '.join(p for p in parts if p)
    return None


def first_datetime(text: str | None) -> dt.datetime | None:
    m = DATETIME_RE.search(text or '')
    if not m:
        return None
    d, h, mi, s = m.groups()
    return dt.datetime.fromisoformat(f'{d} {int(h):02d}:{mi}:{s or "00"}')


def first_effect_gap(when_v: str, fe_v: str) -> float | str | None:
    start = first_datetime(when_v)
    if start is None:
        return None
    if re.search(r'\balready\b', fe_v, re.I):
        return 0.0
    eff = first_datetime(fe_v)
    if eff is None:
        m = TIME_RE.search(fe_v)
        if not m:
            return 'notime'
        h, mi, s = m.groups()
        eff = start.replace(hour=int(h), minute=int(mi), second=int(s or 0))
        if eff < start and start - eff > dt.timedelta(hours=12):
            eff += dt.timedelta(days=1)
    return (eff - start).total_seconds() / 60.0


def blocks_of(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for sec in re.split(r'^## ', text, flags=re.M)[1:]:
        title = sec.split('\n', 1)[0].strip()[:30]
        parts = re.split(r'^### ', sec, flags=re.M)
        out.append((title, parts[0]))
        for item in parts[1:]:
            out.append((item.split('\n', 1)[0].strip()[:30], item))
    return out


def parse_human_number(raw: str) -> float | None:
    """Parse numbers like '4,921.20', '13.8K', '69M', '17.1B'."""
    s = raw.strip().replace(',', '').replace('$', '').replace('~', '')
    m = re.match(r'^(\d+(?:\.\d+)?)\s*([kmb])?$', s, re.I)
    if not m:
        return None
    val = float(m.group(1))
    suf = (m.group(2) or '').lower()
    if suf == 'k':
        val *= 1_000.0
    elif suf == 'm':
        val *= 1_000_000.0
    elif suf == 'b':
        val *= 1_000_000_000.0
    return val


def canonical_section_key(heading: str) -> str:
    h = heading.strip().lower().lstrip('0123456789. ')
    for key, _ in SECTIONS:
        if h.startswith(key):
            return key
    return h


def verify_extraction(
    extraction_path: Path,
    lake_db: Path,
    manifest_path: Path | None = None,
    phases: int = 1,
    sources_path: Path | None = None,
    strict_structure: bool = True,
) -> dict[str, Any]:
    text = extraction_path.read_text(encoding='utf-8')
    problems: list[dict[str, str]] = []

    def add_fail(code: str, msg: str) -> None:
        problems.append({'code': code, 'message': msg})

    # -----------------------------------------------------------------------
    # 1. Spec v2.1 Structure & Word Budgets
    # -----------------------------------------------------------------------
    cap = 3000 + 1000 * (max(1, phases) - 1)
    total_words = words(text)
    if total_words > cap:
        add_fail('word_budget', f'total length: {total_words} words, cap {cap} for {phases} phase(s)')

    raw_sections = re.split(r'^## ', text, flags=re.M)
    sec_map: dict[str, str] = {}
    for sec in raw_sections[1:]:
        heading = sec.split('\n', 1)[0].strip()
        sec_map[canonical_section_key(heading)] = sec

    for title, limit in SECTIONS:
        sec_body = sec_map.get(title)
        if sec_body is None:
            if strict_structure:
                add_fail('missing_section', f'missing section: {title}')
            continue
        w = words(sec_body)
        if limit is not None and w > limit:
            add_fail('section_budget', f"section '{title}': {w} words, cap {limit}")
        if title == 'retro':
            low = sec_body.lower()
            if 'biggest spend' not in low:
                add_fail('missing_subsection', "retro: no 'Biggest spends' table")
            if 'claims against reality' not in low:
                add_fail('missing_subsection', "retro: no 'Claims against reality' line")
        if title == 'project note':
            if 'dead end' not in sec_body.lower():
                add_fail('missing_subsection', "project note: no 'Dead ends' line")

    labels = set(re.findall(r'^### ([SLKYB]\d+)\b', text, flags=re.M))
    items = re.split(r'^### ', text, flags=re.M)[1:]
    counts = {k: 0 for k in FIELDS}
    for item in items:
        m = re.match(r'([SLKYB])(\d+)\b', item)
        if not m:
            continue
        kind, label = m.group(1), m.group(1) + m.group(2)
        counts[kind] += 1
        body = item.split('\n', 1)[1] if '\n' in item else ''
        for f in FIELDS[kind]:
            names = f if isinstance(f, tuple) else (f,)
            if all(field_value(body, n) is None for n in names):
                add_fail('missing_field', f"{label}: missing field '{names[0]}'")
        if kind == 'S':
            fpb = field_value(body, 'First proposed by') or ''
            if not (re.search(r'["“]', fpb) and TIME_RE.search(fpb)):
                add_fail('steering_field', f"{label}: 'First proposed by' needs a quote and a time")
            kv = (field_value(body, 'Kind') or '').lower().split()
            if kv and kv[0].strip(',.;') not in KINDS:
                add_fail('steering_field', f"{label}: kind '{kv[0]}' not in {sorted(KINDS)}")
            if not re.search(r'\[[^\]]*\d[^\]]*\]', body):
                add_fail('missing_citation', f'{label}: no citation')
            when_v = field_value(body, 'When') or ''
            fe_v = field_value(body, 'First effect')
            if first_datetime(when_v) is None:
                add_fail('steering_field', f"{label}: 'When' needs the date and time of the user's message")
            elif fe_v is not None:
                gap = first_effect_gap(when_v, fe_v)
                if gap == 'notime':
                    add_fail('steering_field', f"{label}: 'First effect' needs a time")
                elif isinstance(gap, (int, float)) and gap > FIRST_EFFECT_MAX_MIN and 'delay' not in fe_v.lower():
                    add_fail(
                        'first_effect_gap',
                        f"{label}: first effect {gap:.0f} min after user's message; quote first action or explain 'delay'",
                    )
        elif kind == 'B':
            if not re.search(r'\[[^\]]*\d[^\]]*\]', body):
                add_fail('missing_citation', f'{label}: no citation')
            inputs = field_value(body, 'Inputs')
            if inputs is not None and not re.search(r'\b[0-9a-f]{7,64}\b|[/\\]', inputs):
                add_fail('benchmark_inputs', f"{label}: 'Inputs' needs a commit, content hash, or path")
        else:
            if not re.search(r'\bS\d+\b', body):
                add_fail('missing_s_ref', f'{label}: cites no steering event (S-number)')
        if kind == 'L':
            scope = (field_value(body, 'Scope') or '').lower()
            if not scope.startswith(('project', 'general')):
                add_fail('lesson_scope', f'{label}: scope must be project or general')
            if scope.startswith('general') and not (field_value(body, 'Second project') or '').strip():
                add_fail('lesson_scope', f"{label}: general lesson needs 'Second project' with a citation")
            home = (field_value(body, 'Home') or '').strip().lower()
            if home and not home.startswith(HOMES):
                add_fail('lesson_home', f"{label}: home must start with one of: {', '.join(HOMES)}")
            elif home.startswith('facts lookup'):
                if not re.search(r'\d{4}-\d{2}-\d{2}', field_value(body, 'Last checked') or ''):
                    add_fail('lesson_home', f"{label}: facts lookup needs 'Last checked' date")
            elif home.startswith(('skill', 'systemic issue')):
                want = 'K' if home.startswith('skill') else 'Y'
                refs = re.findall(r'\b' + want + r'\d+\b', home.upper())
                if not refs:
                    add_fail('lesson_home', f"{label}: home '{home.split()[0]}' must name the {want} item")
                for ref in refs:
                    if ref not in labels:
                        add_fail('lesson_home', f"{label}: home names {ref}, which is not in the file")
            elif home.startswith('caveat') and not scope.startswith('general'):
                add_fail('lesson_home', f'{label}: only a general lesson can be a caveat')

    for kind, limit in MAX_ITEMS.items():
        if counts[kind] > limit:
            add_fail('item_budget', f'{counts[kind]} {kind} items, cap {limit}')

    # Repeated 6+ word quotes across >2 blocks (excluding In short)
    blk_list = [(lbl, norm_text(b)) for lbl, b in blocks_of(text) if not lbl.lower().startswith('in short')]
    seen_rep: set[str] = set()
    for q in LONG_QUOTE_RE.findall(text):
        nq = norm_text(q)
        if len(nq.split()) < REPEAT_MIN_WORDS or nq in seen_rep:
            continue
        seen_rep.add(nq)
        places = [lbl for lbl, b in blk_list if nq in b]
        if len(places) > REPEAT_MAX_PLACES:
            add_fail('retold_quote', f'retold: "{q[:50]}" appears in {len(places)} places ({", ".join(places[:4])})')

    if sources_path is not None:
        if not sources_path.exists():
            add_fail('missing_sources', f'sources.md missing at {sources_path}')
        else:
            src_text = sources_path.read_text(encoding='utf-8').lower()
            heads = ' | '.join(re.findall(r'^#{2,4} (.*)$', src_text, flags=re.M))
            for h in SOURCES_HEADINGS:
                if h not in heads:
                    add_fail('sources_heading', f"sources.md: no heading for '{h}'")

    # -----------------------------------------------------------------------
    # 2, 3, 4. Citation Existence, Quote Grounding & Human Attribution Checks
    # -----------------------------------------------------------------------
    lake = open_ro(lake_db)
    turn_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
    block_cache: dict[int, dict[str, Any] | None] = {}

    def load_turn(session_key: str, seq: int) -> dict[str, Any] | None:
        key = (session_key, seq)
        if key in turn_cache:
            return turn_cache[key]
        row = lake.execute(
            """
            SELECT t.turn_id, t.session_key, t.seq, t.role, t.origin_kind, t.origin_detail,
                   t.timestamp, t.text_preview
            FROM turns t
            WHERE t.session_key = ? AND t.seq = ?
            """,
            (session_key, seq),
        ).fetchone()
        if row is None:
            turn_cache[key] = None
            return None
        tid = int(row['turn_id'])
        parts: list[str] = []
        if row['text_preview']:
            parts.append(row['text_preview'])
        for b in lake.execute(
            'SELECT block_id, kind, text FROM blocks WHERE turn_id = ? ORDER BY ordinal ASC',
            (tid,),
        ):
            if b['text']:
                parts.append(b['text'])
        for ti in lake.execute(
            """
            SELECT tool_name, arguments_json, output_text, error_text
            FROM tool_invocations
            WHERE request_turn_id = ? OR response_turn_id = ?
            """,
            (tid, tid),
        ):
            for col in ('arguments_json', 'output_text', 'error_text'):
                if ti[col]:
                    parts.append(ti[col])
        info = {
            'turn_id': tid,
            'session_key': session_key,
            'seq': seq,
            'role': row['role'],
            'origin_kind': row['origin_kind'],
            'origin_detail': row['origin_detail'],
            'timestamp': row['timestamp'],
            'full_text': '\n'.join(parts),
        }
        turn_cache[key] = info
        return info

    def load_block(block_id: int) -> dict[str, Any] | None:
        if block_id in block_cache:
            return block_cache[block_id]
        row = lake.execute(
            'SELECT block_id, session_key, turn_id, kind, text FROM blocks WHERE block_id = ?',
            (block_id,),
        ).fetchone()
        res = dict(row) if row else None
        block_cache[block_id] = res
        return res

    citations_checked = 0
    quotes_checked = 0
    attribution_checked = 0

    try:
        # Walk line-by-line tracking current section, current field, and contiguous blockquotes
        lines = text.splitlines()
        cur_section = ''
        cur_field = ''
        cur_field_text = ''
        in_code = False

        # Group contiguous blockquote lines so > ... + citation on prev/next/same line work seamlessly
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.strip().startswith('```'):
                in_code = not in_code
                i += 1
                continue
            if in_code:
                i += 1
                continue

            if line.startswith('## '):
                cur_section = canonical_section_key(line[3:])
                cur_field = ''
                cur_field_text = ''
                i += 1
                continue
            if line.startswith('### '):
                cur_field = ''
                cur_field_text = ''
                i += 1
                continue

            fm = re.match(r'^\s*[-*]\s*\*\*([^*:]+?):?\*\*:?\s*(.*)$', line)
            if fm:
                cur_field = fm.group(1).strip().lower()
                cur_field_text = fm.group(2).strip()
            elif not line.strip():
                cur_field = ''
                cur_field_text = ''

            # Handle contiguous blockquote block
            if line.lstrip().startswith('>'):
                bq_start = i
                bq_lines: list[str] = []
                while i < len(lines) and lines[i].lstrip().startswith('>'):
                    bq_lines.append(re.sub(r'^\s*>\s?', '', lines[i]))
                    i += 1
                bq_text = '\n'.join(bq_lines).strip()
                # Gather citations inside the blockquote, or on the immediately preceding/following line
                cites = list(CITATION_RE.finditer(bq_text))
                if not cites and bq_start > 0:
                    cites = list(CITATION_RE.finditer(lines[bq_start - 1]))
                if not cites and i < len(lines):
                    cites = list(CITATION_RE.finditer(lines[i]))
                # Clean quote text (strip any trailing citation inside blockquote)
                clean_bq = CITATION_RE.sub('', bq_text).strip().strip('"\'“”` ')
                # Verify citations and match blockquote text
                bq_matched_any = False
                valid_cites: list[tuple[str, int, int | None, dict[str, Any]]] = []
                for cm in cites:
                    sk, seq_s, bid_s = cm.group(1), cm.group(2), cm.group(3)
                    seq = int(seq_s)
                    bid = int(bid_s) if bid_s else None
                    citations_checked += 1
                    tinfo = load_turn(sk, seq)
                    if tinfo is None:
                        add_fail('bogus_citation', f'line {bq_start + 1}: citation [{sk}#{seq}] does not exist in session-lake.sqlite')
                        continue
                    src_for_quote = tinfo['full_text']
                    if bid is not None:
                        binfo = load_block(bid)
                        if binfo is None or binfo['turn_id'] != tinfo['turn_id']:
                            add_fail('bogus_citation', f'line {bq_start + 1}: block_id :{bid} not found on [{sk}#{seq}]')
                            continue
                        src_for_quote = binfo['text'] or ''
                    valid_cites.append((sk, seq, bid, tinfo))
                    if clean_bq and quote_matches_source(clean_bq, src_for_quote):
                        bq_matched_any = True
                if clean_bq and len(clean_bq) >= 6 and valid_cites:
                    quotes_checked += 1
                    if not bq_matched_any:
                        c_str = ', '.join(f'[{sk}#{sq}]' for sk, sq, _, _ in valid_cites)
                        add_fail('misquoted_text', f'line {bq_start + 1}: blockquote "{clean_bq[:80]}" not found in {c_str}')
                    _check_human_attribution(
                        add_fail=add_fail,
                        line_no=bq_start + 1,
                        cur_section=cur_section,
                        cur_field=cur_field,
                        cur_field_text=cur_field_text,
                        line_text=bq_text,
                        valid_cites=valid_cites,
                        has_quote=True,
                        counter_cb=lambda: _inc(),
                    )
                continue

            # Regular line: check all citations on this line
            cites = list(CITATION_RE.finditer(line))
            if cites:
                valid_cites = []
                for cm in cites:
                    sk, seq_s, bid_s = cm.group(1), cm.group(2), cm.group(3)
                    seq = int(seq_s)
                    bid = int(bid_s) if bid_s else None
                    citations_checked += 1
                    tinfo = load_turn(sk, seq)
                    if tinfo is None:
                        add_fail('bogus_citation', f'line {i + 1}: citation [{sk}#{seq}] does not exist in session-lake.sqlite')
                        continue
                    src_text = tinfo['full_text']
                    if bid is not None:
                        binfo = load_block(bid)
                        if binfo is None or binfo['turn_id'] != tinfo['turn_id']:
                            add_fail('bogus_citation', f'line {i + 1}: block_id :{bid} not found on [{sk}#{seq}]')
                            continue
                        src_text = binfo['text'] or ''
                    valid_cites.append((sk, seq, bid, {**tinfo, '_quote_src': src_text}))

                # Match quoted strings on this line against adjacent citation(s)
                line_quotes = list(QUOTE_RE.finditer(line))
                if line_quotes and valid_cites:
                    for qm in line_quotes:
                        qtxt = qm.group(1).strip()
                        if len(qtxt) < 4:
                            continue
                        # Skip pure field labels or citations themselves
                        if CITATION_RE.fullmatch(qtxt):
                            continue
                        quotes_checked += 1
                        # Find nearest valid citation on the line (or check all citations on the line)
                        matched = any(quote_matches_source(qtxt, vc[3]['_quote_src']) for vc in valid_cites)
                        if not matched:
                            c_str = ', '.join(f'[{sk}#{sq}]' for sk, sq, _, _ in valid_cites)
                            add_fail('misquoted_text', f'line {i + 1}: quote "{qtxt[:80]}" not found in {c_str}')

                if valid_cites:
                    checked = _check_human_attribution(
                        add_fail=add_fail,
                        line_no=i + 1,
                        cur_section=cur_section,
                        cur_field=cur_field,
                        cur_field_text=cur_field_text,
                        line_text=line,
                        valid_cites=valid_cites,
                        has_quote=bool(line_quotes),
                        counter_cb=None,
                    )
                    attribution_checked += checked

            i += 1
    finally:
        lake.close()

    # -----------------------------------------------------------------------
    # 5. Deterministic Arithmetic Gate against manifest.json
    # -----------------------------------------------------------------------
    arithmetic_checked = 0
    if manifest_path is not None:
        if not manifest_path.exists():
            add_fail('missing_manifest', f'manifest.json not found at {manifest_path}')
        else:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            arithmetic_checked = _check_arithmetic_against_manifest(text, manifest, add_fail)

    return {
        'extraction': str(extraction_path),
        'total_words': total_words,
        'word_cap': cap,
        'counts': counts,
        'citations_checked': citations_checked,
        'quotes_checked': quotes_checked,
        'attribution_checked': attribution_checked,
        'arithmetic_checked': arithmetic_checked,
        'problems': problems,
        'ok': len(problems) == 0,
    }


def _inc() -> None:
    pass


def _check_human_attribution(
    *,
    add_fail,
    line_no: int,
    cur_section: str,
    cur_field: str,
    cur_field_text: str,
    line_text: str,
    valid_cites: list[tuple[str, int, int | None, dict[str, Any]]],
    has_quote: bool,
    counter_cb,
) -> int:
    """Enforce human-attribution integrity on user-credited sections and fields."""
    require_human = False
    reason = ''
    if cur_section == 'steering':
        if cur_field in USER_REQUIRED_STEERING_FIELDS:
            require_human = True
            reason = f"Steering field '{cur_field}'"
        elif cur_field == 'first proposed by':
            # Only require human when the field credits the user (not agent/chief/lead/tool)
            if re.match(r'^(?:the\s+)?(?:user|principal)\b', cur_field_text, re.I):
                require_human = True
                reason = "Steering 'First proposed by: user'"
        elif cur_field not in AGENT_ALLOWED_STEERING_FIELDS and has_quote:
            # Prose quote inside Steering not explicitly attributed to agent/chief/lead/relay
            if not re.search(r'\b(agent|chief|lead|worker|relay|relayed|automation)\b', line_text, re.I):
                require_human = True
                reason = 'Steering user-credited quote'
    elif cur_section == 'what the user did':
        if has_quote:
            require_human = True
            reason = "'What the user did' quote"

    if not require_human:
        return 0

    checked = 0
    for sk, seq, _bid, tinfo in valid_cites:
        checked += 1
        ok = tinfo.get('origin_kind')
        if ok != 'human':
            detail = tinfo.get('origin_detail') or ''
            add_fail(
                'human_attribution',
                f"line {line_no}: {reason} cites [{sk}#{seq}] whose origin_kind is '{ok}'"
                + (f" ({detail})" if detail else '')
                + " — non-human/relay/automation turn cannot be credited as human",
            )
    return checked


def _check_arithmetic_against_manifest(
    text: str,
    manifest: dict[str, Any],
    add_fail,
) -> int:
    """Check reported project-level totals (sessions, list-price USD, tokens) against manifest.json."""
    checked = 0
    expected_sessions = manifest.get('sessions', {}).get('project_total')
    expected_cost = manifest.get('costs', {}).get('list_price_usd_total')
    tokens = manifest.get('tokens', {})

    # Restrict scan to summary sections (In short, Retro, or explicit top-level metric lines)
    # so incidental numbers in narrative text don't cause false positives.
    summary_chunks: list[str] = []
    for sec in re.split(r'^## ', text, flags=re.M)[1:]:
        head = canonical_section_key(sec.split('\n', 1)[0])
        if head in ('in short', 'retro'):
            summary_chunks.append(sec)
    scan_text = '\n'.join(summary_chunks) if summary_chunks else text

    # 1. Total project sessions: e.g. "Total sessions: 497", "Effort: 497 sessions", "497 project sessions"
    if isinstance(expected_sessions, int) and expected_sessions > 0:
        sess_pats = [
            re.compile(r'\b(?:total\s+(?:project\s+)?sessions|project\s+sessions)\s*[:=]\s*(~|about\s+)?([\d,]+)', re.I),
            re.compile(r'\bEffort\s*:\s*(~|about\s+)?([\d,]+)\s+sessions\b', re.I),
            re.compile(r'(~|about\s+)?([\d,]+)\s+(?:total\s+)?project\s+sessions\b', re.I),
        ]
        for pat in sess_pats:
            for m in pat.finditer(scan_text):
                approx = bool(m.group(1))
                val = parse_human_number(m.group(2))
                if val is None:
                    continue
                checked += 1
                tol = 0.05 if approx else 0.0
                if abs(val - expected_sessions) > max(0.5, expected_sessions * tol):
                    add_fail(
                        'arithmetic_mismatch',
                        f'reported sessions={int(val):,} disagrees with manifest project_total={expected_sessions:,}',
                    )

    # 2. Total list-price USD: e.g. "Total list-price cost: $4,921.20", "about $4,921 at list price", "List-price cost: $4,921.20"
    if isinstance(expected_cost, (int, float)) and expected_cost > 0:
        cost_pats = [
            re.compile(r'\b(?:total\s+)?list[- ]price(?:\s+cost|\s+spend|\s+usd)?\s*[:=]\s*(~|about\s+)?\$([\d,]+(?:\.\d+)?)', re.I),
            re.compile(r'\btotal\s+cost\s*[:=]\s*(~|about\s+)?\$([\d,]+(?:\.\d+)?)', re.I),
            re.compile(r'\btotal\s*[:=]?\s*(~|about\s+)?\$([\d,]+(?:\.\d+)?)\s+at\s+list\s+price\b', re.I),
        ]
        for pat in cost_pats:
            for m in pat.finditer(scan_text):
                approx = bool(m.group(1))
                val = parse_human_number(m.group(2))
                if val is None:
                    continue
                checked += 1
                tol = 0.05 if approx else 0.01
                if abs(val - expected_cost) > max(1.0, expected_cost * tol):
                    add_fail(
                        'arithmetic_mismatch',
                        f'reported list-price cost=${val:,.2f} disagrees with manifest list_price_usd_total=${expected_cost:,.2f}',
                    )

    # 3. Token totals: "Total raw tokens: ...", "Billed output tokens: ...", "Cache read tokens: ...", "Input tokens: ..."
    token_specs = [
        ('total_raw_tokens', r'\btotal\s+(?:raw\s+)?tokens\s*[:=]\s*(~|about\s+)?([\d,.]+\s*[kmb]?)'),
        ('billed_output_tokens', r'\bbilled\s+output\s+tokens\s*[:=]\s*(~|about\s+)?([\d,.]+\s*[kmb]?)'),
        ('cache_read_tokens', r'\bcache\s+read\s+tokens\s*[:=]\s*(~|about\s+)?([\d,.]+\s*[kmb]?)'),
        ('input_tokens', r'\btotal\s+input\s+tokens\s*[:=]\s*(~|about\s+)?([\d,.]+\s*[kmb]?)'),
    ]
    for key, regex_s in token_specs:
        exp_t = tokens.get(key)
        if not isinstance(exp_t, int) or exp_t <= 0:
            continue
        pat = re.compile(regex_s, re.I)
        for m in pat.finditer(scan_text):
            approx = bool(m.group(1)) or bool(re.search(r'[kmb]$', m.group(2).strip(), re.I))
            val = parse_human_number(m.group(2))
            if val is None:
                continue
            checked += 1
            tol = 0.05 if approx else 0.01
            if abs(val - exp_t) > max(10.0, exp_t * tol):
                add_fail(
                    'arithmetic_mismatch',
                    f'reported {key}={int(val):,} disagrees with manifest {key}={exp_t:,}',
                )

    return checked


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description='Verify an Extraction Spec v2.1 Markdown document against session-lake.sqlite and manifest.json.'
    )
    ap.add_argument('target', help='Path to extraction.md or directory containing extraction.md')
    ap.add_argument('--lake-db', default=str(DEFAULT_LAKE_DB), help='Path to session-lake.sqlite (read-only)')
    ap.add_argument('--manifest', default=None, help='Path to dossier manifest.json for arithmetic verification')
    ap.add_argument('--sources', default=None, help='Optional path to sources.md to check required headings')
    ap.add_argument('--phases', type=int, default=1, help='Number of project phases (word cap = 3000 + 1000*(phases-1))')
    ap.add_argument('--no-strict-structure', action='store_true', help='Allow missing Spec v2.1 sections (still checks budgets, citations, quotes, attribution, arithmetic)')
    ap.add_argument('--json', action='store_true', help='Emit JSON report')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.target)
    if target.is_dir():
        extraction_path = target / 'extraction.md'
        sources_path = Path(args.sources) if args.sources else (target / 'sources.md' if (target / 'sources.md').exists() else None)
        manifest_path = Path(args.manifest) if args.manifest else (target / 'manifest.json' if (target / 'manifest.json').exists() else None)
    else:
        extraction_path = target
        sources_path = Path(args.sources) if args.sources else None
        manifest_path = Path(args.manifest) if args.manifest else None

    if not extraction_path.exists():
        print(f'ERROR: extraction file not found: {extraction_path}', file=sys.stderr)
        return 2

    report = verify_extraction(
        extraction_path=extraction_path,
        lake_db=Path(args.lake_db),
        manifest_path=manifest_path,
        phases=args.phases,
        sources_path=sources_path,
        strict_structure=not args.no_strict_structure,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        cnt_str = ', '.join(f'{k}={v}' for k, v in report['counts'].items())
        print(
            f"{report['extraction']}: {report['total_words']}/{report['word_cap']} words; "
            f"items {cnt_str}; citations={report['citations_checked']}, "
            f"quotes={report['quotes_checked']}, attribution={report['attribution_checked']}, "
            f"arithmetic={report['arithmetic_checked']}"
        )
        for p in report['problems']:
            print(f"FAIL [{p['code']}] {p['message']}")
        print('PASS (clean)' if report['ok'] else f"FAIL ({len(report['problems'])} problem(s))")
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
