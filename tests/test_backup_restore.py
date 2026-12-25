"""Exercise the real backup tools offline using only the invented demo conversation."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from lake.paths import REPO_ROOT


@unittest.skipUnless(shutil.which('rclone') and shutil.which('zstd'), 'requires rclone and zstd')
class BackupRestoreTest(unittest.TestCase):
    def run_in(self, home, *args):
        # Neither inherited site settings nor configured remotes belong in this exercise.
        env = {'PATH': os.environ['PATH'], 'HOME': str(home), 'TMPDIR': str(home), 'LAKE_PYTHON': sys.executable,
               'RCLONE_CONFIG': '/dev/null', 'PYTHONDONTWRITEBYTECODE': '1'}
        done = subprocess.run(args, cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def test_restore_then_resync_without_the_original_home(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            original, restored, backup = root / 'original', root / 'restored', root / 'local backup'
            original.mkdir()
            restored.mkdir()
            sample = runpy.run_path(str(REPO_ROOT / 'demo'))
            acap = Path('.local/share/acap-received/demo-host/archive.sqlite')
            lake = Path('.local/share/session-lake/session-lake.sqlite')
            sample['write_archive'](original / acap)
            self.run_in(original, 'bin/lake', 'sync')
            self.run_in(original, sys.executable, '-B', '-m', 'lake.archive.backup_gdrive', '--remote', str(backup))
            original.rename(root / 'unavailable')

            manifest = json.loads((backup / 'manifest.json').read_text())
            files = {'session-lake.sqlite.zst': lake, 'acap/demo-host.archive.sqlite.zst': acap}
            self.assertEqual(set(manifest['files']), set(files))
            for name, relative in files.items():
                compressed = backup / name
                info = manifest['files'][name]
                self.assertEqual(compressed.stat().st_size, info['compressed_bytes'])
                self.assertEqual(hashlib.sha256(compressed.read_bytes()).hexdigest(), info['zst_sha256'])
                target = restored / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                self.run_in(restored, 'zstd', '-d', str(compressed), '-o', str(target))
                self.assertEqual(target.stat().st_size, info['uncompressed_bytes'])
                with closing(sqlite3.connect(target.as_uri() + '?mode=ro', uri=True)) as db:
                    self.assertEqual(db.execute('PRAGMA integrity_check').fetchall(), [('ok',)])
                    if relative == lake:
                        for table in ('sessions', 'turns', 'tool_invocations', 'harness_artifacts'):
                            count = db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                            self.assertEqual(manifest['lake_counts'][table], count)
                    else:
                        self.assertGreater(db.execute('SELECT count(*) FROM latest').fetchone()[0], 0)

            self.run_in(restored, sys.executable, '-B', '-m', 'lake.search.build_fts', '--rebuild')
            search = ('bin/lake', 'search', 'idempotency key', '--json')
            hits = json.loads(self.run_in(restored, *search))['results']
            self.assertEqual([(h['session_key'], h['turn_seq']) for h in hits], [(sample['SESSION'], 6)])
            report = json.loads(self.run_in(restored, 'bin/lake', 'sync', '--json'))
            self.assertEqual(report['sources'], [{'path': str(restored / acap), 'host': 'demo-host'}])
            self.assertEqual(report['errors'], [])
            self.assertEqual(report['ingest'], {'sessions_new': 0, 'sessions_updated': 0, 'artifacts_new': 0})
            self.assertEqual(json.loads(self.run_in(restored, *search))['results'], hits)

            # A restored lake alone could still answer the search if the archive were unusable.
            fresh = root / 'from archive'
            (fresh / acap).parent.mkdir(parents=True)
            shutil.copyfile(restored / acap, fresh / acap)
            report = json.loads(self.run_in(fresh, 'bin/lake', 'sync', '--json'))
            self.assertEqual(report['errors'], [])
            self.assertEqual(report['ingest']['sessions_new'], 1)
            self.assertEqual(json.loads(self.run_in(fresh, *search))['results'], hits)
