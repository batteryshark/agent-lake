#!/usr/bin/env python3
"""Unit tests for sync_lake.py. Every database lives in a temporary directory."""
from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_config
import sync_lake

NOW = datetime(2026, 6, 30, 12, 0, tzinfo=timezone.utc)
BIG_OUT = 'outhead ' + 'x' * 3000 + ' outtail'
BIG_ERR = 'errhead ' + 'e' * 3000 + ' errtail'
BIG_ARG = 'a' * 2000
LONG_TEXT = 'words ' * 400

# The parts of ACap's archive format that the parser reads.
ACAP_SCHEMA = """
CREATE TABLE revisions(
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, session_id TEXT NOT NULL, item_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL, slot TEXT NOT NULL, kind TEXT NOT NULL, rev INTEGER NOT NULL,
    seq INTEGER NOT NULL, data TEXT NOT NULL,
    UNIQUE(source, session_id, item_id, ordinal, slot, rev)
);
CREATE VIEW latest AS
    SELECT r.* FROM revisions r WHERE NOT EXISTS (
        SELECT 1 FROM revisions n
        WHERE (n.source,n.session_id,n.item_id,n.ordinal,n.slot)
            = (r.source,r.session_id,r.item_id,r.ordinal,r.slot) AND n.rev > r.rev);
"""


class AcapFixture:
    """A writable synthetic ACap archive."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(ACAP_SCHEMA)

    def put(self, sid: str, item: str, kind: str, seq: int, data: dict) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            key = ('claude-cli', sid, item)
            rev, = db.execute(
                'SELECT COALESCE(MAX(rev), 0) + 1 FROM revisions WHERE (source, session_id, item_id) = (?, ?, ?)', key,
            ).fetchone()
            db.execute(
                "INSERT INTO revisions(source,session_id,item_id,ordinal,slot,kind,rev,seq,data) VALUES(?,?,?,0,'',?,?,?,?)",
                (*key, kind, rev, seq, json.dumps(data)),
            )

    def message(self, sid: str, seq: int, text: str, when: datetime, role: str = 'user') -> None:
        self.put(sid, f'm{seq}', 'message', seq, {'role': role, 'timestamp': when.isoformat(), 'payload': {'text': text}})

    def tool(self, sid: str, seq: int, output: str, when: datetime, *, error: bool = False) -> None:
        call, ts = f'call{seq}', when.isoformat()
        self.put(sid, f'c{seq}', 'tool_call', seq,
                 {'call_id': call, 'timestamp': ts, 'payload': {'name': 'Bash', 'input': {'command': BIG_ARG}}})
        self.put(sid, f'r{seq}', 'tool_result', seq + 1,
                 {'call_id': call, 'timestamp': ts, 'payload': {'content': output, 'is_error': error}})

    def full_session(self, sid: str, project: str, when: datetime) -> None:
        """human, thinking, tool ok (call+result), tool error (call+result), agent, plus a memory."""
        ts = when.isoformat()
        self.put(sid, sid, 'session', 0, {'directory': f'/srv/projects/{project}', 'title': sid, 'timestamp': ts})
        self.message(sid, 1, f'human {sid} {LONG_TEXT}', when)
        self.put(sid, 't2', 'thinking', 2, {'timestamp': ts, 'payload': {'text': f'thinking {LONG_TEXT}'}})
        self.tool(sid, 3, BIG_OUT, when)
        self.tool(sid, 5, BIG_ERR, when, error=True)
        self.message(sid, 7, f'agent {LONG_TEXT}', when, role='assistant')
        self.put(sid, 'mem', 'memory', 8, {'name': 'MEMORY.md', 'text': f'memory {sid} {LONG_TEXT}'})


class SyncLakeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lake, self.fts = self.root / 'lake.sqlite', self.root / 'fts.sqlite'
        # Defaults must never resolve to a real database or config file.
        for name in ('default_lake_db', 'default_fts_db', 'default_raw_lake_db'):
            patcher = mock.patch.object(sync_lake, name, return_value=self.root / f'{name}.sqlite')
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {site_config.CONFIG_ENV: os.devnull})
        env.start()
        self.addCleanup(env.stop)
        self.acap = AcapFixture(self.root / 'acap' / 'archive.sqlite')

    def sync(self, *, sources=None, **kwargs):
        kwargs = {'skip_fts': True, 'now': NOW, **kwargs}
        report = sync_lake.sync_lake(
            self.lake, self.fts, sync_lake.discover_acap_sources(sources or [self.acap.path]), **kwargs)
        self.assertEqual(report['errors'], [])
        return report

    def query(self, sql, *params, db=None):
        with closing(sqlite3.connect(db or self.lake)) as conn:
            return conn.execute(sql, params).fetchall()

    def dump(self):
        with closing(sqlite3.connect(self.lake)) as conn:
            # INSERT OR IGNORE advances the autoincrement counters even when it adds no row.
            return [line for line in conn.iterdump() if '"sqlite_sequence"' not in line]

    def key(self, sid):
        return self.query('SELECT session_key FROM sessions WHERE native_id = ?', sid)[0][0]

    def tools(self, sid):
        return self.query(
            'SELECT is_error, arguments_json, output_text FROM tool_invocations WHERE session_key = ? ORDER BY invocation_id',
            self.key(sid))

    def blocks(self, sid):
        return self.query(
            'SELECT t.seq, b.kind, b.text, b.raw_json FROM blocks b JOIN turns t USING (turn_id) '
            'WHERE b.session_key = ? ORDER BY t.seq', self.key(sid))

    def watermark(self, sid):
        return self.query(
            'SELECT tier, compacted_through_seq FROM session_compaction WHERE session_key = ?', self.key(sid))[0]

    def search(self, term, table='fts_blocks'):
        return self.query(f'SELECT session_key FROM {table} WHERE {table} MATCH ?', term, db=self.fts)


class IngestTest(SyncLakeTest):
    def test_ingest_then_idempotent_second_sync(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.acap.full_session('s2', 'beta', NOW - timedelta(days=30))
        archive_before = self.acap.path.read_bytes()
        first = self.sync()
        self.assertEqual(first['ingest'], {'sessions_new': 2, 'sessions_updated': 0, 'artifacts_new': 2})
        counts = [self.query(f'SELECT COUNT(*) FROM {t}')[0][0]
                  for t in ('sessions', 'turns', 'blocks', 'tool_invocations', 'harness_artifacts')]
        self.assertEqual(counts, [2, 14, 14, 4, 2])

        before = self.dump()
        second = self.sync()
        self.assertEqual(second['ingest'], {'sessions_new': 0, 'sessions_updated': 0, 'artifacts_new': 0})
        self.assertEqual(second['compaction']['sessions'], 0)
        self.assertEqual(self.dump(), before)
        self.assertEqual(self.acap.path.read_bytes(), archive_before)

    def test_appended_turns_update_the_session(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.sync()
        self.acap.message('s1', 9, 'follow-up', NOW)
        self.assertEqual(self.sync()['ingest']['sessions_updated'], 1)
        self.assertEqual(self.query('SELECT turn_count FROM sessions'), [(8,)])
        self.assertEqual(self.query('SELECT COUNT(*), COUNT(DISTINCT seq) FROM turns'), [(8, 8)])
        self.assertEqual(self.query('SELECT COUNT(*) FROM tool_invocations'), [(2,)])

    def test_in_place_revision_updates_the_session(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.sync(skip_fts=False)
        self.acap.message('s1', 7, 'final xylophone answer', NOW, role='assistant')
        self.assertEqual(self.sync(skip_fts=False)['ingest']['sessions_updated'], 1)
        self.assertEqual(self.blocks('s1')[-1][2], 'final xylophone answer')
        self.assertEqual(len(self.search('xylophone')), 1)
        self.assertEqual(self.sync()['ingest']['sessions_updated'], 0)

    def test_overlapping_archives_do_not_duplicate_or_flip(self):
        other = AcapFixture(self.root / 'other' / 'archive.sqlite')
        for archive in (self.acap, other):
            archive.full_session('s1', 'alpha', NOW)
        other.message('s1', 9, 'only in the longer copy', NOW)
        sources = [self.acap.path, other.path]
        dry = self.sync(sources=sources, dry_run=True)
        self.assertEqual(self.sync(sources=sources)['ingest'], dry['ingest'])
        before = self.dump()
        self.sync(sources=sources)
        self.assertEqual(self.dump(), before)
        self.assertEqual(self.query('SELECT turn_count FROM sessions'), [(8,)])

    def test_bad_session_and_bad_archive_are_reported_and_isolated(self):
        self.acap.full_session('bad', 'alpha', NOW)
        self.acap.message('bad', 9, 'lone surrogate \ud800', NOW)
        self.acap.full_session('good', 'alpha', NOW)
        broken = self.root / 'broken.sqlite'
        broken.write_bytes(b'not a database' * 100)
        report = sync_lake.sync_lake(
            self.lake, self.fts, sync_lake.discover_acap_sources([broken, self.acap.path]), skip_fts=True, now=NOW)
        self.assertEqual(self.query('SELECT native_id FROM sessions'), [('good',)])
        self.assertEqual(self.query('SELECT COUNT(*) FROM turns'), [(7,)])
        self.assertTrue(any('broken.sqlite' in e for e in report['errors']))
        self.assertTrue(any(':bad: UnicodeEncodeError' in e for e in report['errors']))

    def test_unexpected_failure_rolls_back_ingest(self):
        self.acap.full_session('s1', 'alpha', NOW)
        with mock.patch.object(sync_lake.LakeWriter, 'resolve_session_trees', side_effect=sqlite3.OperationalError('disk')):
            with self.assertRaises(sqlite3.OperationalError):
                self.sync()
        self.assertEqual(self.query('SELECT COUNT(*) FROM sessions'), [(0,)])

    def test_discovery_and_hosts(self):
        share = self.root / '.local' / 'share'
        for rel in ('acap', 'acap-received/peer-a', 'acap-received/peer-b/replica1'):
            AcapFixture(share / rel / 'archive.sqlite')
        with mock.patch.object(site_config.socket, 'gethostname', return_value='This-Box'):
            found = sync_lake.discover_acap_sources(home=self.root)
        self.assertEqual([s.host for s in found], ['this-box', 'peer-a', 'peer-b'])
        with self.assertRaises(FileNotFoundError):
            sync_lake.discover_acap_sources([self.root / 'missing.sqlite'])


class CompactionTest(SyncLakeTest):
    def test_session_compacts_only_after_cooling(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.sync()
        raw_tools, raw_blocks = self.tools('s1'), self.blocks('s1')
        artifacts = self.query('SELECT * FROM harness_artifacts')
        self.assertEqual(raw_tools[0][2], BIG_OUT)
        self.assertEqual(self.watermark('s1'), ('hot_raw', None))

        self.sync(now=NOW + timedelta(days=6))
        self.assertEqual((self.tools('s1'), self.blocks('s1')), (raw_tools, raw_blocks))

        report = self.sync(now=NOW + timedelta(days=8))['compaction']
        self.assertEqual([report[k] for k in ('sessions', 'tool_outputs', 'tool_arguments', 'tool_result_blocks')], [1, 1, 1, 1])
        self.assertEqual(self.watermark('s1'), ('tier1_compacted', 7))
        ok, err = self.tools('s1')
        out_stub = f'{BIG_OUT[:300]}\n... [compacted: {len(BIG_OUT)} chars] ...\n{BIG_OUT[-150:]}'
        raw_args = raw_tools[0][1]
        self.assertEqual(ok, (0, f'{raw_args[:300]} ... [compacted: {len(raw_args)} chars] ... {raw_args[-150:]}', out_stub))
        self.assertEqual(err, raw_tools[1])
        expected = [(s, k, out_stub if text == BIG_OUT else text, raw) for s, k, text, raw in raw_blocks]
        self.assertEqual(self.blocks('s1'), expected)
        self.assertEqual(self.query('SELECT * FROM harness_artifacts'), artifacts)

        # A later sync, even with a smaller limit, leaves finished sessions alone.
        self.sync(now=NOW + timedelta(days=9), max_tool_chars=100)
        self.assertEqual(self.tools('s1')[0], ok)

    def test_resumed_session_returns_to_raw_then_recompacts(self):
        self.acap.full_session('s1', 'alpha', NOW - timedelta(days=30))
        self.sync()
        self.assertEqual(self.watermark('s1'), ('tier1_compacted', 7))
        self.acap.message('s1', 9, 'back again', NOW)
        self.sync()
        self.assertEqual(self.watermark('s1'), ('hot_raw', None))
        self.assertEqual(self.tools('s1')[0][2], BIG_OUT)
        self.sync(now=NOW + timedelta(days=8))
        self.assertEqual(self.watermark('s1'), ('tier1_compacted', 8))
        self.assertIn('[compacted: ', self.tools('s1')[0][2])

    def test_stale_watermark_advances_without_restubbing(self):
        self.acap.full_session('s1', 'alpha', NOW - timedelta(days=30))
        self.sync()
        stub = self.tools('s1')[0]
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.execute('UPDATE session_compaction SET compacted_through_seq = 3')
        self.sync(max_tool_chars=100)
        self.assertEqual(self.watermark('s1'), ('tier1_compacted', 7))
        self.assertEqual(self.tools('s1')[0], stub)

    def test_small_limit_never_grows_text(self):
        old = NOW - timedelta(days=30)
        self.acap.put('s1', 's1', 'session', 0, {'directory': '/srv/projects/alpha'})
        for seq, size in ((1, 8), (3, 45), (5, 400)):
            self.acap.tool('s1', seq, 'z' * size, old)
        self.sync(max_tool_chars=1)
        lengths = [len(t[2]) for t in self.tools('s1')]
        self.assertEqual(lengths[0], 8)
        self.assertLessEqual(lengths[1], 45)
        self.assertLess(lengths[2], 50)

    def test_pins_persist_until_replaced(self):
        for sid, project in (('p', 'Pinned'), ('u', 'other')):
            self.acap.full_session(sid, project, NOW - timedelta(days=30))
        self.sync(pin_projects=['PINNED'])
        self.assertEqual(self.watermark('p'), ('pinned_raw', None))
        self.assertEqual(self.tools('p')[0][2], BIG_OUT)
        self.assertIn('[compacted: ', self.tools('u')[0][2])

        self.assertEqual(self.sync()['compaction']['pinned_projects'], ['pinned'])
        self.assertEqual(self.tools('p')[0][2], BIG_OUT)
        self.sync(pin_projects=[])
        self.assertEqual(self.watermark('p'), ('tier1_compacted', 7))


class DryRunTest(SyncLakeTest):
    def test_dry_run_writes_nothing_and_predicts_the_real_run(self):
        self.acap.full_session('cooling', 'alpha', NOW - timedelta(days=3))
        self.acap.full_session('resumed', 'alpha', NOW - timedelta(days=30))
        self.sync()
        self.acap.message('resumed', 9, 'more', NOW - timedelta(days=20))
        self.acap.full_session('new-old', 'alpha', NOW - timedelta(days=40))
        self.acap.full_session('new-hot', 'alpha', NOW + timedelta(days=4))
        later = NOW + timedelta(days=5)
        before, before_bytes = self.dump(), self.lake.read_bytes()

        dry = self.sync(dry_run=True, skip_fts=False, now=later)
        self.assertEqual(self.dump(), before)
        self.assertEqual(self.lake.read_bytes(), before_bytes)
        self.assertFalse(self.fts.exists())
        self.assertIsNone(dry['fts'])

        real = self.sync(now=later)
        self.assertEqual(real['ingest'], {'sessions_new': 2, 'sessions_updated': 1, 'artifacts_new': 2})
        self.assertEqual(real['compaction']['sessions'], 3)
        self.assertEqual((dry['ingest'], dry['compaction']), (real['ingest'], real['compaction']))

    def test_dry_run_does_not_create_a_missing_lake(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.assertEqual(self.sync(dry_run=True)['ingest']['sessions_new'], 1)
        self.assertFalse(self.lake.exists())

    def test_dry_run_on_lake_without_compaction_tables(self):
        self.acap.full_session('s1', 'alpha', NOW - timedelta(days=30))
        self.sync()
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.executescript('DROP TABLE session_compaction; DROP TABLE compaction_meta;')
        before = self.dump()
        # Such a lake also predates recorded site settings, which must be accepted explicitly.
        with self.assertRaisesRegex(ValueError, 'before site settings'):
            self.sync(dry_run=True)
        self.assertEqual(self.sync(dry_run=True, accept_site_policy=True)['compaction']['sessions'], 1)
        self.assertEqual(self.dump(), before)


class FtsTest(SyncLakeTest):
    def test_new_sessions_become_searchable_incrementally(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.assertEqual(self.sync(skip_fts=False)['fts']['mode'], 'full')
        self.acap.full_session('s2', 'alpha', NOW)
        self.acap.message('s2', 9, 'a very distinctive marmalade', NOW)
        self.assertEqual(self.search('marmalade'), [])

        fts = self.sync(skip_fts=False)['fts']
        self.assertEqual((fts['mode'], fts['sessions_updated'], fts['artifacts_updated']), ('incremental', 1, 1))
        self.assertEqual(self.search('marmalade'), [(self.key('s2'),)])
        self.assertEqual(self.sync(skip_fts=False)['fts']['sessions_updated'], 0)

    def test_index_follows_compaction_even_after_skipped_refresh(self):
        self.acap.full_session('s1', 'alpha', NOW)
        self.acap.tool('s1', 10, 'y' * 1000 + ' buriedword ' + 'y' * 1000, NOW)
        self.sync(skip_fts=False)
        self.assertEqual(len(self.search('buriedword', 'fts_tools')), 1)
        later = NOW + timedelta(days=8)
        self.sync(now=later)  # compacts, but leaves the index for later
        self.assertEqual(self.sync(now=later, skip_fts=False)['fts']['sessions_updated'], 1)
        self.assertEqual(self.search('buriedword', 'fts_tools'), [])
        self.assertEqual(len(self.search('errtail', 'fts_tools')), 1)
        self.assertEqual(self.sync(now=later, skip_fts=False)['fts']['sessions_updated'], 0)


class CliTest(SyncLakeTest):
    def run_main(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = sync_lake.main(
                ['--lake-db', str(self.lake), '--fts-db', str(self.fts), '--acap-db', str(self.acap.path), *extra])
        return code, out.getvalue(), err.getvalue()

    def test_json_and_text_output(self):
        self.acap.full_session('s1', 'alpha', datetime.now(timezone.utc))
        code, out, _ = self.run_main('--json')
        self.assertEqual((code, json.loads(out)['ingest']['sessions_new']), (0, 1))
        code, out, _ = self.run_main('--dry-run', '--pin-projects', 'alpha', 'beta')
        self.assertEqual(code, 0)
        self.assertIn('dry run', out)
        self.assertIn('alpha, beta', out)
        self.assertLess(len(out.splitlines()), 24)

    def test_refuses_unsafe_targets(self):
        for flags in (['--lake-db', str(self.root / 'default_raw_lake_db.sqlite')],
                      ['--fts-db', str(self.lake)],
                      ['--acap-db', str(self.root / 'missing.sqlite')],
                      ['--hot-days', '-1']):
            with self.subTest(flags=flags):
                code, out, err = self.run_main(*flags)
                self.assertEqual((code, out), (2, ''))
                self.assertIn('sync_lake:', err)
        self.assertFalse(self.lake.exists())


if __name__ == '__main__':
    unittest.main()
