"""Read-only SQLite access, FTS5 syntax and ranked results shared by lake and evaluation."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3
from typing import Any

HL_START = '\x01'
HL_END = '\x02'

FTS_OPERATORS = {'AND', 'OR', 'NOT', 'NEAR'}
TOKEN_RE = re.compile(r'"[^"]*"|\S+')
SEARCH_MODES = ('auto', 'strict', 'relaxed')
RELAXED_ANCHOR_DF_BUDGET = 60000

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
        with closing(sqlite3.connect(':memory:')) as mem:
            mem.execute("CREATE VIRTUAL TABLE q USING fts5(t, tokenize='porter unicode61')")
            mem.execute('CREATE VIRTUAL TABLE qv USING fts5vocab(q, row)')
            originals: dict[str, str] = {}
            for word in unique_words:
                mem.execute('DELETE FROM q')
                mem.execute('INSERT INTO q(t) VALUES (?)', (word,))
                for (stem,) in mem.execute('SELECT term FROM qv'):
                    originals.setdefault(stem, word)
            return list(originals.items())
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
