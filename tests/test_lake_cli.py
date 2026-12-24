#!/usr/bin/env python3
"""Unit tests for lake search tiered FTS retrieval, operator passthrough, and match-centered rerank windows."""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

from pathlib import Path
from contextlib import redirect_stderr
import io
import sqlite3
import tempfile
import unittest

from lake import cli
from lake.search import query, rerank


def make_test_fts_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE VIRTUAL TABLE fts_blocks USING fts5(
            session_key UNINDEXED,
            harness UNINDEXED,
            host UNINDEXED,
            project_name UNINDEXED,
            role UNINDEXED,
            origin_kind UNINDEXED,
            block_kind UNINDEXED,
            turn_seq UNINDEXED,
            started_at UNINDEXED,
            content,
            tokenize='porter unicode61'
        );
        CREATE VIRTUAL TABLE fts_tools USING fts5(
            session_key UNINDEXED,
            harness UNINDEXED,
            host UNINDEXED,
            project_name UNINDEXED,
            tool_name,
            canonical_tool UNINDEXED,
            is_error UNINDEXED,
            status UNINDEXED,
            arguments_text,
            output_text,
            error_text,
            tokenize='porter unicode61'
        );
        CREATE VIRTUAL TABLE fts_artifacts USING fts5(
            artifact_id UNINDEXED,
            harness UNINDEXED,
            host UNINDEXED,
            artifact_kind UNINDEXED,
            name,
            relative_path,
            session_key UNINDEXED,
            content_text,
            tokenize='porter unicode61'
        );
        """
    )
    # Seed blocks: doc 1 matches all terms of a strict query, docs 2-4 match subsets
    conn.executemany(
        """
        INSERT INTO fts_blocks(
            rowid, session_key, harness, host, project_name, role,
            origin_kind, block_kind, turn_seq, started_at, content
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                1, 'ses_exact', 'opencode', 'laptop', 'archive-kit', 'assistant',
                'agent', 'thinking', 11, '2026-12-01T00:00:00Z',
                'MSZIP cabinet decompression throws invalid distance too far back across CFDATA blocks.',
            ),
            (
                2, 'ses_partial_high', 'opencode', 'laptop', 'archive-kit', 'assistant',
                'agent', 'thinking', 12, '2026-12-01T00:01:00Z',
                'MSZIP sliding window decompression spans previous CFDATA blocks with invalid distance.',
            ),
            (
                3, 'ses_partial_mid', 'opencode', 'laptop', 'archive-kit', 'assistant',
                'agent', 'thinking', 13, '2026-12-01T00:02:00Z',
                'Cabinet archive header inspection and MSZIP block framing notes.',
            ),
            (
                4, 'ses_excluded', 'opencode', 'laptop', 'archive-kit', 'assistant',
                'agent', 'text', 14, '2026-12-01T00:03:00Z',
                'MSZIP legacy deprecation note without sliding window details.',
            ),
            (
                5, 'ses_other_proj', 'claude', 'laptop', 'transport', 'assistant',
                'agent', 'text', 1, '2026-12-01T00:04:00Z',
                'ExampleVPN IPv4 receiver authenticates peer senders using compare_digest.',
            ),
        ],
    )
    # Seed a long tool output with a deep traceback at the tail
    deep_output = ('INFO: running setup step\n' * 150) + 'Traceback (most recent call last):\n  File "test_shape.py", line 62\nAssertionError: prematch-base-length mismatch\n'
    conn.execute(
        """
        INSERT INTO fts_tools(
            rowid, session_key, harness, host, project_name, tool_name,
            canonical_tool, is_error, status, arguments_text, output_text, error_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            10, 'ses_err', 'opencode', 'builder', 'shapes', 'bash', 'shell',
            1, 'error', 'pytest test_shape.py', deep_output, '',
        ),
    )
    conn.execute(
        """
        INSERT INTO fts_artifacts(
            artifact_id, harness, host, artifact_kind, name, relative_path, session_key, content_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            549, 'claude', 'laptop', 'memory', 'shapes-full-stop-20261127.md',
            'memory/shapes-full-stop-20261127.md', None,
            'Shapes full stop on November 27 after three failed imports.',
        ),
    )
    conn.commit()
    conn.close()


class TestLakeCliQueryParsing(unittest.TestCase):
    def test_stems_keep_first_spelling_and_query_order(self):
        self.assertEqual(query.stem_query_words('The files run FILE running'),
                         [('file', 'files'), ('run', 'run')])
        self.assertEqual(query.stem_query_words('Running'), [('run', 'Running')])

    def test_explicit_fts_operator_detection(self) -> None:
        cols = {'content'}
        self.assertTrue(query.has_explicit_fts_syntax('"memory card"', cols))
        self.assertTrue(query.has_explicit_fts_syntax('mszip OR cabinet', cols))
        self.assertTrue(query.has_explicit_fts_syntax('mszip AND cabinet', cols))
        self.assertTrue(query.has_explicit_fts_syntax('mszip NOT legacy', cols))
        self.assertTrue(query.has_explicit_fts_syntax('NEAR(mszip cabinet, 5)', cols))
        self.assertTrue(query.has_explicit_fts_syntax('shapes*', cols))
        self.assertTrue(query.has_explicit_fts_syntax('content:mszip', cols))

        # Plain-text queries (including lowercase 'not', 'and', 'or', and punctuation) are NOT explicit FTS
        self.assertFalse(query.has_explicit_fts_syntax('why did MSZIP decompression fail', cols))
        self.assertFalse(query.has_explicit_fts_syntax('lamps.gd play.json eval == not found', cols))
        self.assertFalse(query.has_explicit_fts_syntax('foo:bar unknown column token', cols))

    def test_cli_parser_defaults_and_flags(self) -> None:
        parser = cli.build_parser()
        args_default = parser.parse_args(['search', 'hello', 'world'])
        self.assertEqual(args_default.mode, 'auto')
        self.assertEqual(args_default.rerank_max_chars, rerank.DEFAULT_RERANK_MAX_CHARS)

        args_custom = parser.parse_args(['search', '--mode', 'strict', '--rerank-max-chars', '4096', 'hello'])
        self.assertEqual(args_custom.mode, 'strict')
        self.assertEqual(args_custom.rerank_max_chars, 4096)

        args_rel = parser.parse_args(['search', '--mode', 'relaxed', 'hello'])
        self.assertEqual(args_rel.mode, 'relaxed')

        args_art = parser.parse_args(['artifacts', '--query', 'full stop', '--mode', 'strict'])
        self.assertEqual(args_art.mode, 'strict')


class TestLakeCliTieredSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / 'test-fts.sqlite'
        make_test_fts_db(self.db_path)
        self.fts = query.open_readonly(self.db_path, 'test-fts')

    def tearDown(self) -> None:
        self.fts.close()
        self.tmpdir.cleanup()

    def test_strict_vs_auto_vs_relaxed_paraphrase(self) -> None:
        # Contains extra paraphrase words ('error', 'window', 'failed') absent from doc 1
        q = 'why did MSZIP cabinet decompression error fail on sliding window distance'

        strict_res = query.search_blocks(
            self.fts, q, project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='strict',
        )
        self.assertEqual(strict_res, [])

        auto_res = query.search_blocks(
            self.fts, q, project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='auto',
        )
        self.assertGreaterEqual(len(auto_res), 2)
        skeys = [r['session_key'] for r in auto_res]
        self.assertIn('ses_exact', skeys)
        self.assertIn('ses_partial_high', skeys)

        relaxed_res = query.search_blocks(
            self.fts, q, project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='relaxed',
        )
        self.assertGreaterEqual(len(relaxed_res), 2)

    def test_auto_merges_strict_first_then_relaxed_deduplicated(self) -> None:
        # Doc 1 matches ALL terms strictly; Docs 2 and 3 match subsets via relaxed fallback
        q = 'MSZIP cabinet decompression invalid distance'
        res = query.search_blocks(
            self.fts, q, project='archive-kit', harness=None, origin=None, kind=None,
            limit=5, include_preview=False, mode='auto',
        )
        ids = [r['block_id'] for r in res]
        # STRICT hit (block 1) must be ranked first and never duplicated
        self.assertEqual(ids[0], 1)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn(2, ids)

    def test_auto_respects_explicit_fts_operators_verbatim(self) -> None:
        # NOT operator must NOT trigger relaxed fallback that brings back excluded docs
        res_not = query.search_blocks(
            self.fts, 'MSZIP NOT legacy', project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='auto',
        )
        skeys = [r['session_key'] for r in res_not]
        self.assertNotIn('ses_excluded', skeys)
        self.assertIn('ses_exact', skeys)

        # Quoted phrase that does not exist must return 0 hits even in auto mode (no relaxed fallback)
        res_phrase = query.search_blocks(
            self.fts, '"nonexistent exact phrase" MSZIP', project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='auto',
        )
        self.assertEqual(res_phrase, [])

        # Prefix wildcard respected verbatim
        res_prefix = query.search_blocks(
            self.fts, 'decompr*', project='archive-kit', harness=None, origin=None, kind=None,
            limit=10, include_preview=False, mode='auto',
        )
        self.assertEqual({r['session_key'] for r in res_prefix}, {'ses_exact', 'ses_partial_high'})

    def test_full_preview_returned_for_rerank_windowing(self) -> None:
        res = query.search_tools(
            self.fts, 'test_shape.py prematch-base-length Traceback',
            errors_only=True, project='shapes', harness=None,
            limit=5, include_preview=True, mode='auto',
        )
        self.assertEqual(len(res), 1)
        # Full >3000-char output is preserved before windowing (no 800-char SQL substr truncation)
        self.assertGreater(len(res[0]['output_preview']), 3000)
        doc = rerank.build_rerank_doc(res[0], query='test_shape.py prematch-base-length Traceback', max_chars=1200)
        self.assertLessEqual(len(doc), 1250)
        self.assertIn('prematch-base-length', doc)
        self.assertIn('Traceback', doc)


class TestMatchCenteredWindow(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        txt = 'Short document mentioning ExampleVPN IPv4.'
        out = rerank.extract_match_window(txt, 'ExampleVPN IPv4', max_chars=2000)
        self.assertEqual(out, txt)

    def test_deep_match_in_long_doc_preserved_with_head(self) -> None:
        head = 'TITLE: Orchestra Worker Brief #42\nGoal: inspect dispatch limits.\n'
        filler = ('Routine status log line without relevant keywords.\n' * 160)  # ~7,800 chars
        needle = 'CRITICAL FINDING: orchestra send rejects 14.6KB doctrine messages due to hardcoded 10KB size limit.\n'
        tail = ('Trailing boilerplate summary line.\n' * 80)
        doc = head + filler + needle + tail

        out = rerank.extract_match_window(
            doc,
            'why does orchestra send reject 14.6KB doctrine message 10KB size limit',
            max_chars=1800,
        )
        self.assertLessEqual(len(out), 1800)
        self.assertIn('Orchestra Worker Brief #42', out)
        self.assertIn('14.6KB doctrine messages', out)
        self.assertIn('10KB size limit', out)

    def test_prefers_densest_multi_term_cluster(self) -> None:
        # Early isolated mention of 'WAL' vs deep dense cluster matching 'ExampleVPN', 'WAL', 'routing'
        early = 'Intro mentions WAL once in passing.\n' + ('padding text line here.\n' * 200)
        dense = 'Deep section: evaluating ExampleVPN transport routing alongside SQLite WAL open mode.\n'
        rest = ('more padding text line here.\n' * 100)
        doc = early + dense + rest

        out = rerank.extract_match_window(
            doc, 'evaluating ExampleVPN transport routing SQLite WAL open mode', max_chars=1200,
        )
        self.assertLessEqual(len(out), 1200)
        self.assertIn('evaluating ExampleVPN transport routing', out)
        self.assertIn('SQLite WAL open mode', out)

    def test_no_literal_match_falls_back_to_head_and_tail(self) -> None:
        head = 'START_MARKER: session preamble\n'
        mid = ('middle filler content\n' * 300)
        tail = 'END_MARKER: final root cause summary\n'
        doc = head + mid + tail

        out = rerank.extract_match_window(doc, 'completely unrelated zzzqqq', max_chars=1000)
        self.assertLessEqual(len(out), 1000)
        self.assertIn('START_MARKER', out)
        self.assertIn('END_MARKER', out)


class TestRerankAbstentionAndFallback(unittest.TestCase):
    def test_abstain_threshold_resolution(self) -> None:
        self.assertEqual(rerank.resolve_abstain_threshold('rerank', None, True), 0.955)
        self.assertEqual(rerank.resolve_abstain_threshold('rerank-qwen3-8b', None, True), 0.955)
        self.assertEqual(rerank.resolve_abstain_threshold('rerank-zerank2-4b', None, True), 0.535)
        self.assertEqual(rerank.resolve_abstain_threshold('rerank', 0.80, True), 0.80)
        self.assertIsNone(rerank.resolve_abstain_threshold('rerank', None, False))

    def test_strict_guard_and_min_score_abstention(self) -> None:
        cands = [
            {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's_strict', 'lexical_tier': 'strict', 'bm25_score': -12.0, 'content_preview': 'exact match'},
            {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's_relaxed', 'lexical_tier': 'relaxed', 'bm25_score': -8.0, 'content_preview': 'partial match'},
        ]
        orig_post = rerank.post_json
        try:
            # Reranker slightly prefers relaxed over strict, both pass calibrated threshold -> strict guard protects s_strict
            rerank.post_json = lambda url, payload, timeout=60.0: {
                'results': [
                    {'index': 1, 'relevance_score': 0.72},
                    {'index': 0, 'relevance_score': 0.68},
                ]
            }
            meta: dict = {}
            out = rerank.rerank_candidates(
                'exact symbol', cands, rerank_url='http://127.0.0.1:8780/v1/rerank',
                rerank_model='rerank-zerank2-4b', limit=5, min_score=0.535, strict_guard=True, meta_out=meta,
            )
            self.assertEqual([r['session_key'] for r in out], ['s_strict', 's_relaxed'])
            self.assertFalse(meta['abstained'])

            # Relaxed-only candidates all below threshold -> clean abstention (0 hits)
            relaxed_cands = [
                {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's_r1', 'lexical_tier': 'relaxed', 'bm25_score': -12.0, 'content_preview': 'partial 1'},
                {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's_r2', 'lexical_tier': 'relaxed', 'bm25_score': -8.0, 'content_preview': 'partial 2'},
            ]
            rerank.post_json = lambda url, payload, timeout=60.0: {
                'results': [
                    {'index': 0, 'relevance_score': 0.41},
                    {'index': 1, 'relevance_score': 0.35},
                ]
            }
            meta2: dict = {}
            out2 = rerank.rerank_candidates(
                'false premise decoy', relaxed_cands, rerank_url='http://127.0.0.1:8780/v1/rerank',
                rerank_model='rerank-zerank2-4b', limit=5, min_score=0.535, strict_guard=True, meta_out=meta2,
            )
            self.assertEqual(out2, [])
            self.assertTrue(meta2['abstained'])
            self.assertEqual(meta2['filtered_below_threshold'], 2)
        finally:
            rerank.post_json = orig_post

    def test_unreachable_reranker_falls_back_to_bm25(self) -> None:
        import urllib.error
        cands = [
            {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's1', 'bm25_score': -10.0, 'content_preview': 'doc 1'},
            {'scope': 'blocks', 'harness': 'claude', 'block_kind': 'text', 'origin_kind': 'agent', 'session_key': 's2', 'bm25_score': -8.0, 'content_preview': 'doc 2'},
        ]
        orig_post = rerank.post_json
        try:
            def _boom(url, payload, timeout=60.0):
                raise urllib.error.URLError('connection refused')
            rerank.post_json = _boom
            meta: dict = {}
            with redirect_stderr(io.StringIO()) as warnings:
                out = rerank.rerank_candidates(
                    'query', cands, rerank_url='http://127.0.0.1:8780/v1/rerank',
                    rerank_model='rerank', limit=2, min_score=0.955, fallback_on_error=True, meta_out=meta,
                )
            self.assertIn('falling back to BM25', warnings.getvalue())
            self.assertEqual([r['session_key'] for r in out], ['s1', 's2'])
            self.assertTrue(meta['rerank_fallback'])
        finally:
            rerank.post_json = orig_post


if __name__ == '__main__':
    unittest.main()
