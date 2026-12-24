"""Rehearse interrupted compaction and mistaken index destinations with disposable files."""
from contextlib import closing, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest

from lake.paths import SCHEMA_SQL_PATH
from lake.search import build_fts
from lake.archive import compact_lake


class OutputSafety(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lake = self.root / 'lake.sqlite'
        with closing(sqlite3.connect(self.lake)) as db:
            db.executescript(SCHEMA_SQL_PATH.read_text())

    def test_wrong_index_path_then_recovery(self):
        other = self.root / 'other.sqlite'
        other.write_bytes(b'preserve')
        before = self.lake.read_bytes()
        args = ['--lake-db', str(self.lake), '--quiet', '--rebuild', '--fts-db']
        with redirect_stderr(io.StringIO()):
            for dest in (self.lake, other):
                self.assertEqual(build_fts.main([*args, str(dest)]), 2)
        self.assertEqual(self.lake.read_bytes(), before)
        self.assertEqual(other.read_bytes(), b'preserve')
        index = self.root / 'index.sqlite'
        self.assertEqual(build_fts.main([*args, str(index)]), 0)
        with self.assertRaisesRegex(ValueError, 'different lake'):
            build_fts.should_full_build(index, False, other)
        with closing(sqlite3.connect(index)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM fts_blocks').fetchone(), (0,))
        self.assertEqual(self.lake.read_bytes(), before)

    def test_compaction_preserves_source_policy(self):
        with closing(sqlite3.connect(self.lake)) as db, db:
            db.execute('CREATE TABLE compaction_meta(key TEXT PRIMARY KEY, value TEXT)')
            db.execute("INSERT INTO compaction_meta VALUES ('site_policy', 'source policy')")
        output = self.root / 'copy.sqlite'
        with redirect_stdout(io.StringIO()):
            compact_lake.compact_lake(self.lake, output)
        with closing(sqlite3.connect(output)) as db:
            self.assertEqual(db.execute("SELECT value FROM compaction_meta WHERE key='site_policy'").fetchone(),
                             ('source policy',))

    def test_failed_overwrite_preserves_last_good_copy(self):
        previous = self.root / 'copy.sqlite'
        with redirect_stdout(io.StringIO()):
            compact_lake.compact_lake(self.lake, previous)
        saved = previous.read_bytes()
        invalid = self.root / 'invalid.sqlite'
        invalid.write_bytes(b'broken archive')
        with self.assertRaises(sqlite3.DatabaseError):
            compact_lake.compact_lake(invalid, previous, overwrite=True)
        self.assertEqual(previous.read_bytes(), saved)
        self.assertEqual(list(self.root.glob('.compact-*')), [])
