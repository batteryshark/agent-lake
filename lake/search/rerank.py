"""Select match windows and optionally rerank candidates through an HTTP endpoint."""
from __future__ import annotations

from collections import defaultdict
import json
import re
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from lake.search.query import STOPWORDS

DEFAULT_RERANK_MAX_CHARS = 6000
DEFAULT_LLAMA_SWAP_RERANK_URL = 'http://127.0.0.1:8780/v1/rerank'
DEFAULT_RERANK_MODEL = 'rerank'
RERANK_ABSTAIN_THRESHOLDS: dict[str, float] = {
    'rerank': 0.955,
    'rerank-qwen3-8b': 0.955,
    'rerank-zerank2-4b': 0.535,
}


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
