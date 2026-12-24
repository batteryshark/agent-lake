#!/usr/bin/env python3
"""Grounded retrieval & decoy-abstention benchmark for session-lake.

Strictly read-only against session-lake.sqlite and session-lake-fts.sqlite.
Enforces CPU-only execution (CUDA_VISIBLE_DEVICES="") so GPU workloads are never touched.

Supports:
  - BM25 baseline across FTS5 query modes:
      * strict  : implicit-AND prepare_fts_query()
      * auto    : lake_cli.py tiered STRICT -> fast selective RELAXED fallback (default CLI mode)
      * relaxed : stopword-filtered naive FTS5 OR shortlist (recall upper-bound reference)
      * both    : runs strict and relaxed side by side
      * all     : runs strict, auto, and relaxed side by side
  - Optional pluggable reranker scorer:
      * --scorer none     : raw BM25 order (baseline)
      * --scorer http     : calls --rerank-url (llama.cpp / vLLM / Cohere / TEI /v1/rerank)
      * --scorer dry-run  : exercises full candidate extraction + truncation accounting without network/ML deps

Reports:
  - Top-1, Top-5, Top-20 shortlist recall (overall, by category, by query_style)
  - MRR@20
  - Query latency p50 / p95 (ms)
  - Real retrieved-chunk truncation rates at 256, 512, 1024, 4096 tokens and lake_cli.py's 2000-char clip
  - Positive vs Decoy score separation (median/p25/p75, AUROC, decoy FPR at 80%/90% positive recall)
"""
from __future__ import annotations

import os

# Enforce CPU-only before any optional imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys
import time
from typing import Any, Protocol
import urllib.error
import urllib.parse
import urllib.request

# Reuse read-only helpers & exact FTS5 preparation from lake_cli.py
SESSION_LAKE_DIR = Path(__file__).resolve().parent.parent
if str(SESSION_LAKE_DIR) not in sys.path:
    sys.path.insert(0, str(SESSION_LAKE_DIR))

from lake_cli import (  # noqa: E402
    DEFAULT_FTS_DB,
    DEFAULT_LAKE_DB,
    DEFAULT_RERANK_MAX_CHARS,
    build_rerank_doc,
    execute_fts,
    open_readonly,
    prepare_fts_query,
    project_filter_sql,
    search_artifacts,
    search_blocks,
    search_tools,
)

STOPWORDS = {
    "a", "an", "the", "did", "does", "do", "was", "were", "is", "are", "be",
    "to", "of", "from", "in", "on", "at", "by", "for", "with", "about", "into",
    "over", "under", "across", "during", "before", "after", "when", "where",
    "why", "what", "which", "who", "how", "should", "must", "can", "could",
    "would", "it", "its", "this", "that", "these", "those", "and", "or", "not",
    "without", "versus", "vs", "many", "there", "only", "instead", "keep",
}

RELAXED_TOK_RE = re.compile(r"[A-Za-z0-9_./:-]+")


# ---------------------------------------------------------------------------
# Pluggable Scorer Interface
# ---------------------------------------------------------------------------

class RerankScorer(Protocol):
    name: str

    def score(self, query: str, docs: list[str]) -> list[float]:
        """Return one relevance score per doc (higher = more relevant)."""
        ...


class NoopBM25Scorer:
    name = "bm25_raw"

    def score(self, query: str, docs: list[str]) -> list[float]:
        raise NotImplementedError("NoopBM25Scorer uses BM25 scores directly.")


class DryRunLengthScorer:
    """Deterministic zero-dependency stub exercising the pluggable rerank pipeline."""

    name = "dry_run_lexical_overlap"

    def score(self, query: str, docs: list[str]) -> list[float]:
        q_terms = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_]+", query)
            if t.lower() not in STOPWORDS and len(t) >= 2
        }
        if not q_terms:
            return [0.0 for _ in docs]
        out: list[float] = []
        for d in docs:
            d_low = d.lower()
            hits = sum(1 for t in q_terms if t in d_low)
            out.append(hits / len(q_terms))
        return out


@dataclass
class HttpRerankScorer:
    url: str
    model: str | None = None
    timeout: float = 60.0

    @property
    def name(self) -> str:
        return f"http:{self.model or self.url}"

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        parsed = urllib.parse.urlparse(self.url)
        path = parsed.path.rstrip("/")
        if path.endswith("/rerank") or path.endswith("/v1/rerank"):
            urls = [self.url]
        else:
            base = self.url.rstrip("/")
            urls = [f"{base}/v1/rerank", f"{base}/rerank"]

        payload: dict[str, Any] = {"query": query, "documents": docs, "top_n": len(docs)}
        if self.model:
            payload["model"] = self.model

        resp_data: Any = None
        last_err: Exception | None = None
        for url in urls:
            try:
                resp_data = self._post_json(url, payload)
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace") if e.fp else ""
                if e.code == 404 and len(urls) > 1:
                    last_err = e
                    continue
                if e.code in (400, 422) and "texts" in body.lower():
                    tei_payload: dict[str, Any] = {"query": query, "texts": docs}
                    if self.model:
                        tei_payload["model"] = self.model
                    resp_data = self._post_json(url, tei_payload)
                    break
                raise RuntimeError(f"Reranker POST {url} failed (HTTP {e.code}): {body[:300]}")
            except urllib.error.URLError as e:
                raise RuntimeError(f"Could not reach reranker at {url}: {e.reason}")

        if resp_data is None:
            raise RuntimeError(f"Reranker request failed: {last_err}")

        items = resp_data.get("results") if isinstance(resp_data, dict) else resp_data
        if not isinstance(items, list):
            raise RuntimeError(f"Unexpected reranker response format: {str(resp_data)[:200]}")

        scores = [float("-inf")] * len(docs)
        for entry in items:
            if isinstance(entry, dict) and "index" in entry:
                idx = int(entry["index"])
                if 0 <= idx < len(docs):
                    scores[idx] = float(entry.get("relevance_score", entry.get("score", 0.0)))
        return scores

    def _post_json(self, url: str, payload: dict[str, Any]) -> Any:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# FTS5 retrieval (strict AND vs relaxed OR) + full chunk length inspection
# ---------------------------------------------------------------------------

def build_relaxed_or_query(raw: str) -> str:
    tokens = RELAXED_TOK_RE.findall(raw)
    kept: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower().strip(".,;:?!()[]{}\"'")
        if not low or low in STOPWORDS or len(low) <= 1:
            continue
        if low in seen:
            continue
        seen.add(low)
        if re.fullmatch(r"[A-Za-z0-9_]+", tok):
            kept.append(tok)
        else:
            esc = tok.replace('"', '""')
            kept.append(f'"{esc}"')
    if not kept:
        return prepare_fts_query(raw, set())
    return " OR ".join(kept)


def retrieve_candidates(
    fts: sqlite3.Connection,
    case: dict[str, Any],
    *,
    mode: str,
    top_k: int,
    doc_clip_chars: int,
) -> list[dict[str, Any]]:
    raw_q = case["query"]
    scope = case["scope"]
    project = case.get("project")
    kind = case.get("kind")

    # Directly evaluate lake_cli.py's production tiered search functions for 'auto'
    if mode == "auto":
        if scope == "blocks":
            cands = search_blocks(
                fts,
                raw_q,
                project=project,
                harness=None,
                origin=None,
                kind=kind,
                limit=top_k,
                include_preview=True,
                mode="auto",
            )
            for c in cands:
                c["full_chars"] = len(c.get("content_preview") or "")
            return cands
        if scope in ("tools", "errors"):
            cands = search_tools(
                fts,
                raw_q,
                errors_only=(scope == "errors"),
                project=project,
                harness=None,
                limit=top_k,
                include_preview=True,
                mode="auto",
            )
            for c in cands:
                c["full_chars"] = (
                    len(c.get("arguments_preview") or "")
                    + len(c.get("output_preview") or "")
                    + len(c.get("error_preview") or "")
                )
            return cands
        if scope == "artifacts":
            cands = search_artifacts(
                fts,
                raw_q,
                lake_db=None,
                project=None,
                harness=None,
                artifact_kind=None,
                limit=top_k,
                include_preview=True,
                mode="auto",
            )
            for c in cands:
                c["full_chars"] = len(c.get("content_preview") or "")
            return cands
        raise ValueError(f"Unsupported scope: {scope}")

    if mode == "strict":
        valid_cols = (
            {"content"}
            if scope == "blocks"
            else {"tool_name", "arguments_text", "output_text", "error_text"}
            if scope in ("tools", "errors")
            else {"name", "relative_path", "content_text"}
        )
        fts_q = prepare_fts_query(raw_q, valid_cols)
    elif mode == "relaxed":
        fts_q = build_relaxed_or_query(raw_q)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    clip = max(2000, doc_clip_chars)

    if scope == "blocks":
        where = ["fts_blocks MATCH ?"]
        params: list[Any] = []
        if project:
            cond, val = project_filter_sql("project_name", project)
            where.append(cond)
            params.append(val)
        if kind:
            where.append("LOWER(block_kind) = LOWER(?)")
            params.append(kind)
        params.append(top_k)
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
                length(content) AS full_chars,
                substr(content, 1, {clip}) AS content_preview
            FROM fts_blocks
            WHERE {' AND '.join(where)}
            ORDER BY bm25_score
            LIMIT ?
        """
        rows = execute_fts(fts, sql, fts_q, raw_q, params)
        return [
            {
                "scope": "blocks",
                "block_id": r["block_id"],
                "session_key": r["session_key"],
                "harness": r["harness"],
                "host": r["host"],
                "project_name": r["project_name"] or None,
                "role": r["role"],
                "origin_kind": r["origin_kind"],
                "block_kind": r["block_kind"],
                "turn_seq": r["turn_seq"],
                "started_at": r["started_at"],
                "bm25_score": float(r["bm25_score"]),
                "full_chars": int(r["full_chars"] or 0),
                "content_preview": r["content_preview"] or "",
                "snippet": "",
            }
            for r in rows
        ]

    if scope in ("tools", "errors"):
        where = ["fts_tools MATCH ?"]
        params = []
        if scope == "errors":
            where.append("(is_error = 1 OR status = 'error')")
        if project:
            cond, val = project_filter_sql("project_name", project)
            where.append(cond)
            params.append(val)
        params.append(top_k)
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
                length(COALESCE(arguments_text,'')) + length(COALESCE(output_text,'')) + length(COALESCE(error_text,'')) AS full_chars,
                substr(arguments_text, 1, 1200) AS arguments_preview,
                substr(output_text, 1, {clip}) AS output_preview,
                substr(error_text, 1, {clip}) AS error_preview
            FROM fts_tools
            WHERE {' AND '.join(where)}
            ORDER BY bm25_score
            LIMIT ?
        """
        rows = execute_fts(fts, sql, fts_q, raw_q, params)
        return [
            {
                "scope": scope,
                "invocation_id": r["invocation_id"],
                "session_key": r["session_key"],
                "harness": r["harness"],
                "host": r["host"],
                "project_name": r["project_name"] or None,
                "tool_name": r["tool_name"],
                "canonical_tool": r["canonical_tool"],
                "is_error": int(r["is_error"]),
                "status": r["status"],
                "bm25_score": float(r["bm25_score"]),
                "full_chars": int(r["full_chars"] or 0),
                "arguments_preview": r["arguments_preview"] or "",
                "output_preview": r["output_preview"] or "",
                "error_preview": r["error_preview"] or "",
                "snippet": "",
            }
            for r in rows
        ]

    if scope == "artifacts":
        where = ["fts_artifacts MATCH ?"]
        params = [top_k]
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
                length(COALESCE(content_text,'')) AS full_chars,
                substr(content_text, 1, {clip}) AS content_preview
            FROM fts_artifacts
            WHERE {' AND '.join(where)}
            ORDER BY bm25_score
            LIMIT ?
        """
        rows = execute_fts(fts, sql, fts_q, raw_q, params)
        return [
            {
                "scope": "artifacts",
                "artifact_id": int(r["artifact_id"]),
                "harness": r["harness"],
                "host": r["host"],
                "artifact_kind": r["artifact_kind"],
                "name": r["name"],
                "relative_path": r["relative_path"] or None,
                "session_key": r["session_key"] or None,
                "bm25_score": float(r["bm25_score"]),
                "full_chars": int(r["full_chars"] or 0),
                "content_preview": r["content_preview"] or "",
                "snippet": "",
            }
            for r in rows
        ]

    raise ValueError(f"Unsupported scope: {scope}")


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def is_match(case: dict[str, Any], cand: dict[str, Any]) -> bool:
    exp_aids = set(case.get("expected_artifact_ids") or [])
    if exp_aids and cand.get("artifact_id") in exp_aids:
        return True
    exp_skeys = set(case.get("expected_session_keys") or [])
    if exp_skeys and cand.get("session_key") in exp_skeys:
        return True
    return False


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / total


def decoy_fpr_at_pos_recall(pos_scores: list[float], neg_scores: list[float], target_recall: float) -> dict[str, Any]:
    if not pos_scores or not neg_scores:
        return {"threshold": None, "achieved_pos_recall": None, "decoy_fpr": None, "decoys_opened": 0}
    # Highest threshold that retains >= target_recall of positives
    s_pos = sorted(pos_scores)
    drop_allowed = int(math.floor((1.0 - target_recall) * len(s_pos)))
    thresh = s_pos[min(len(s_pos) - 1, drop_allowed)]
    achieved_rec = sum(1 for x in pos_scores if x >= thresh) / len(pos_scores)
    opened = sum(1 for x in neg_scores if x >= thresh)
    return {
        "threshold": round(thresh, 4),
        "achieved_pos_recall": round(achieved_rec, 4),
        "decoy_fpr": round(opened / len(neg_scores), 4),
        "decoys_opened": opened,
        "decoy_total": len(neg_scores),
    }


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def evaluate(
    fts: sqlite3.Connection,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    top_k: int,
    scorer: RerankScorer | None,
    doc_clip_chars: int,
    abstain_threshold: float | None,
) -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    rerank_latencies_ms: list[float] = []
    cand_char_lengths: list[int] = []
    matched_doc_lengths: list[int] = []

    for case in cases:
        t0 = time.perf_counter()
        cands = retrieve_candidates(fts, case, mode=mode, top_k=top_k, doc_clip_chars=doc_clip_chars)
        t_fts = time.perf_counter()

        # Assign higher-is-better score: -bm25_score by default (SQLite FTS5 bm25 is more negative = better)
        for c in cands:
            c["eval_score"] = -c["bm25_score"]
            cand_char_lengths.append(c["full_chars"])

        rr_ms = 0.0
        if scorer is not None and cands:
            docs = [build_rerank_doc(c, query=case["query"], max_chars=doc_clip_chars) for c in cands]
            tr0 = time.perf_counter()
            scores = scorer.score(case["query"], docs)
            rr_ms = (time.perf_counter() - tr0) * 1000.0
            rerank_latencies_ms.append(rr_ms)
            for c, s in zip(cands, scores):
                c["rerank_score"] = float(s)
                c["eval_score"] = float(s)
            cands.sort(key=lambda x: x["eval_score"], reverse=True)

        total_ms = (time.perf_counter() - t0) * 1000.0
        fts_ms = (t_fts - t0) * 1000.0
        latencies_ms.append(total_ms)

        top1_score = cands[0]["eval_score"] if cands else 0.0
        abstained = (not cands) or (abstain_threshold is not None and top1_score < abstain_threshold)

        rank = 0
        if not case["is_decoy"]:
            for i, c in enumerate(cands, 1):
                if is_match(case, c):
                    rank = i
                    matched_doc_lengths.append(c["full_chars"])
                    break

        per_case.append({
            "id": case["id"],
            "is_decoy": case["is_decoy"],
            "project": case["project"],
            "category": case["category"],
            "query_style": case["query_style"],
            "scope": case["scope"],
            "retrieved_count": len(cands),
            "rank": rank,
            "top1_score": round(top1_score, 4),
            "top1_bm25": round(cands[0]["bm25_score"], 4) if cands else None,
            "top1_id": (
                f"artifact:{cands[0]['artifact_id']}"
                if cands and cands[0]["scope"] == "artifacts"
                else (cands[0]["session_key"] if cands else None)
            ),
            "abstained": abstained,
            "fts_ms": round(fts_ms, 2),
            "rerank_ms": round(rr_ms, 2),
            "total_ms": round(total_ms, 2),
        })

    positives = [r for r in per_case if not r["is_decoy"]]
    decoys = [r for r in per_case if r["is_decoy"]]

    def rank_metrics(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if not n:
            return {"n": 0}
        top1 = sum(1 for r in subset if r["rank"] == 1)
        top5 = sum(1 for r in subset if 1 <= r["rank"] <= 5)
        top20 = sum(1 for r in subset if 1 <= r["rank"] <= 20)
        mrr = sum(1.0 / r["rank"] for r in subset if r["rank"] > 0) / n
        zero_hits = sum(1 for r in subset if r["retrieved_count"] == 0)
        return {
            "n": n,
            "top1": top1,
            "top1_pct": round(top1 / n * 100, 1),
            "top5": top5,
            "top5_pct": round(top5 / n * 100, 1),
            "top20_shortlist": top20,
            "top20_pct": round(top20 / n * 100, 1),
            "mrr": round(mrr, 4),
            "zero_hit_queries": zero_hits,
        }

    by_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in positives}):
        by_category[cat] = rank_metrics([r for r in positives if r["category"] == cat])

    by_style: dict[str, Any] = {}
    for st in sorted({r["query_style"] for r in positives}):
        by_style[st] = rank_metrics([r for r in positives if r["query_style"] == st])

    # Score separation: positives vs decoys
    pos_all_scores = [r["top1_score"] for r in positives]
    pos_hit_scores = [r["top1_score"] for r in positives if r["rank"] > 0]
    decoy_scores = [r["top1_score"] for r in decoys]
    decoy_nonempty = [r for r in decoys if r["retrieved_count"] > 0]

    # Truncation profile of retrieved top-K candidates (3.5 chars/token for code+logs)
    def trunc_stats(lengths: list[int]) -> dict[str, Any]:
        if not lengths:
            return {"n": 0}
        n = len(lengths)
        return {
            "n": n,
            "mean_chars": round(sum(lengths) / n, 1),
            "p50_chars": int(percentile([float(x) for x in lengths], 0.50) or 0),
            "p90_chars": int(percentile([float(x) for x in lengths], 0.90) or 0),
            "p95_chars": int(percentile([float(x) for x in lengths], 0.95) or 0),
            "gt_256tok_pct": round(sum(1 for x in lengths if x > 256 * 3.5) / n * 100, 1),
            "gt_512tok_pct": round(sum(1 for x in lengths if x > 512 * 3.5) / n * 100, 1),
            "gt_2000c_cli_clip_pct": round(sum(1 for x in lengths if x > 2000) / n * 100, 1),
            "gt_1024tok_pct": round(sum(1 for x in lengths if x > 1024 * 3.5) / n * 100, 1),
            "gt_4096tok_pct": round(sum(1 for x in lengths if x > 4096 * 3.5) / n * 100, 1),
        }

    auroc_all = compute_auroc(pos_all_scores, decoy_scores)
    auroc_hits = compute_auroc(pos_hit_scores, decoy_scores)

    sep = {
        "positive_top1_score_median": round(median(pos_all_scores), 4) if pos_all_scores else None,
        "positive_top1_score_p25": round(percentile(pos_all_scores, 0.25) or 0.0, 4) if pos_all_scores else None,
        "positive_hit_top1_median": round(median(pos_hit_scores), 4) if pos_hit_scores else None,
        "decoy_top1_score_median": round(median(decoy_scores), 4) if decoy_scores else None,
        "decoy_top1_score_p75": round(percentile(decoy_scores, 0.75) or 0.0, 4) if decoy_scores else None,
        "decoy_nonempty_count": len(decoy_nonempty),
        "decoy_total": len(decoys),
        "auroc_all_pos_vs_decoy": round(auroc_all, 4) if auroc_all is not None else None,
        "auroc_retrieved_pos_vs_decoy": round(auroc_hits, 4) if auroc_hits is not None else None,
        "at_80pct_pos_recall": decoy_fpr_at_pos_recall(pos_hit_scores, decoy_scores, 0.80),
        "at_90pct_pos_recall": decoy_fpr_at_pos_recall(pos_hit_scores, decoy_scores, 0.90),
    }
    if abstain_threshold is not None:
        sep["fixed_threshold"] = {
            "threshold": abstain_threshold,
            "decoys_abstained": sum(1 for r in decoys if r["abstained"]),
            "decoys_opened": sum(1 for r in decoys if not r["abstained"]),
            "positives_abstained": sum(1 for r in positives if r["abstained"]),
        }

    return {
        "mode": mode,
        "scorer": scorer.name if scorer else "bm25_raw",
        "top_k": top_k,
        "doc_clip_chars": doc_clip_chars,
        "overall_positive": rank_metrics(positives),
        "by_category": by_category,
        "by_query_style": by_style,
        "latency_ms": {
            "total_p50": round(percentile(latencies_ms, 0.50) or 0.0, 2),
            "total_p95": round(percentile(latencies_ms, 0.95) or 0.0, 2),
            "rerank_p50": round(percentile(rerank_latencies_ms, 0.50) or 0.0, 2) if rerank_latencies_ms else 0.0,
            "rerank_p95": round(percentile(rerank_latencies_ms, 0.95) or 0.0, 2) if rerank_latencies_ms else 0.0,
        },
        "truncation_on_retrieved_candidates": trunc_stats(cand_char_lengths),
        "truncation_on_matched_ground_truth": trunc_stats(matched_doc_lengths),
        "decoy_separation": sep,
        "per_case": per_case,
    }


def print_summary(report: dict[str, Any]) -> None:
    ov = report["overall_positive"]
    lat = report["latency_ms"]
    tr = report["truncation_on_retrieved_candidates"]
    mtr = report["truncation_on_matched_ground_truth"]
    sep = report["decoy_separation"]

    print(f"\n================ {report['mode'].upper()} | scorer={report['scorer']} ================")
    print(
        f"Positives (n={ov['n']}): "
        f"Top-1={ov['top1']}/{ov['n']} ({ov['top1_pct']}%) | "
        f"Top-5={ov['top5']}/{ov['n']} ({ov['top5_pct']}%) | "
        f"Top-20={ov['top20_shortlist']}/{ov['n']} ({ov['top20_pct']}%) | "
        f"MRR={ov['mrr']:.4f} | zero-hit={ov['zero_hit_queries']}"
    )
    print("  By query_style:")
    for st, m in report["by_query_style"].items():
        print(f"    {st:20s}: Top-1={m['top1']}/{m['n']} ({m['top1_pct']}%) Top-5={m['top5']}/{m['n']} Top-20={m['top20_shortlist']}/{m['n']} MRR={m['mrr']:.4f}")
    print("  By category:")
    for cat, m in report["by_category"].items():
        print(f"    {cat:20s}: Top-1={m['top1']}/{m['n']} ({m['top1_pct']}%) Top-5={m['top5']}/{m['n']} Top-20={m['top20_shortlist']}/{m['n']} MRR={m['mrr']:.4f}")
    print(f"Latency: total p50={lat['total_p50']}ms p95={lat['total_p95']}ms (rerank p50={lat['rerank_p50']}ms p95={lat['rerank_p95']}ms)")
    if tr.get("n"):
        print(
            f"Candidate lengths (n={tr['n']}): mean={tr['mean_chars']}c p50={tr['p50_chars']}c p90={tr['p90_chars']}c p95={tr['p95_chars']}c | "
            f">256t={tr['gt_256tok_pct']}% >512t={tr['gt_512tok_pct']}% >2000c(cli)={tr['gt_2000c_cli_clip_pct']}% >1024t={tr['gt_1024tok_pct']}% >4096t={tr['gt_4096tok_pct']}%"
        )
    if mtr.get("n"):
        print(
            f"Matched GT chunks (n={mtr['n']}): mean={mtr['mean_chars']}c p50={mtr['p50_chars']}c p90={mtr['p90_chars']}c | "
            f">256t={mtr['gt_256tok_pct']}% >512t={mtr['gt_512tok_pct']}% >2000c(cli)={mtr['gt_2000c_cli_clip_pct']}% >1024t={mtr['gt_1024tok_pct']}%"
        )
    print(
        f"Decoy separation: decoys returning hits={sep['decoy_nonempty_count']}/{sep['decoy_total']} | "
        f"pos_med={sep['positive_top1_score_median']} (hit_med={sep['positive_hit_top1_median']}) vs decoy_med={sep['decoy_top1_score_median']} (p75={sep['decoy_top1_score_p75']}) | "
        f"AUROC(all)={sep['auroc_all_pos_vs_decoy']} AUROC(hit)={sep['auroc_retrieved_pos_vs_decoy']}"
    )
    r80 = sep["at_80pct_pos_recall"]
    r90 = sep["at_90pct_pos_recall"]
    print(
        f"  Decoy FPR @80% pos recall: {r80['decoys_opened']}/{r80.get('decoy_total',0)} ({r80['decoy_fpr']}) [thr={r80['threshold']}] | "
        f"@90% pos recall: {r90['decoys_opened']}/{r90.get('decoy_total',0)} ({r90['decoy_fpr']}) [thr={r90['threshold']}]"
    )
    print("  Per-case details:")
    for r in report["per_case"]:
        tag = "DECOY" if r["is_decoy"] else f"rank={r['rank']:2d}"
        print(f"    {r['id']:36s} [{tag}] hits={r['retrieved_count']:2d} score={r['top1_score']:7.3f} ms={r['total_ms']:6.1f} top1={r['top1_id']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate session-lake retrieval & decoy abstention (CPU-only).")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.json"))
    parser.add_argument("--fts-db", type=Path, default=DEFAULT_FTS_DB)
    parser.add_argument("--lake-db", type=Path, default=DEFAULT_LAKE_DB)
    parser.add_argument("--mode", choices=("auto", "strict", "relaxed", "both", "all"), default="all")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--doc-clip-chars",
        type=int,
        default=DEFAULT_RERANK_MAX_CHARS,
        help=f"Max chars for match-centered reranker doc window (default {DEFAULT_RERANK_MAX_CHARS}).",
    )
    parser.add_argument("--scorer", choices=("none", "http", "dry-run"), default="none")
    parser.add_argument("--rerank-url", default=None)
    parser.add_argument("--rerank-model", default=None)
    parser.add_argument("--abstain-threshold", type=float, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = payload["cases"]

    scorer: RerankScorer | None = None
    if args.scorer == "http":
        if not args.rerank_url:
            raise SystemExit("Error: --rerank-url is required with --scorer http")
        scorer = HttpRerankScorer(url=args.rerank_url, model=args.rerank_model)
    elif args.scorer == "dry-run":
        scorer = DryRunLengthScorer()

    if args.mode == "all":
        modes = ["strict", "auto", "relaxed"]
    elif args.mode == "both":
        modes = ["strict", "relaxed"]
    else:
        modes = [args.mode]
    fts = open_readonly(args.fts_db, "FTS5 search index")
    try:
        reports = []
        for m in modes:
            rep = evaluate(
                fts,
                cases,
                mode=m,
                top_k=args.top_k,
                scorer=scorer,
                doc_clip_chars=args.doc_clip_chars,
                abstain_threshold=args.abstain_threshold,
            )
            reports.append(rep)
            print_summary(rep)
    finally:
        fts.close()

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"reports": reports}, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
