#!/usr/bin/env python3
"""Tests for site settings and the tools that depend on them. Synthetic data, temporary HOME, no network."""
from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
import os
import shutil
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

with mock.patch.dict(os.environ, {'SESSION_LAKE_CONFIG': os.devnull}):
    from lake import paths, policy, site_config
    from lake.archive import backup_gdrive, canonicalize_hosts, ingest_all, sync_lake
    from lake.extraction import extract_project
    from lake.parsers import codex
    from lake.parsers.acap_ingester import parse_acap_artifacts
    from tests.test_sync_lake import NOW, AcapFixture

ROOT = Path(__file__).resolve().parents[1]
SITE = """
[hosts]
local = "desk"
[hosts.aliases]
Old-Desk = "desk"
"old-lap" = "lap"
[hosts.peers]
travel = "lap"
[exclude]
folders = ["Diary"]
[projects]
anchors = ["archive (old)", "projects"]
"""


class SiteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.bin = self.home / 'bin'
        self.bin.mkdir()
        self.env = {'HOME': str(self.home), 'PATH': f'{self.bin}:/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'}
        env = mock.patch.dict(os.environ, self.env, clear=True)
        env.start()
        self.addCleanup(env.stop)
        host = mock.patch.object(site_config.socket, 'gethostname', return_value='Old-Desk')
        host.start()
        self.addCleanup(host.stop)
        self.reload()
        self.lake, self.fts = self.home / 'lake.sqlite', self.home / 'fts.sqlite'
        self.share = self.home / '.local' / 'share'

    def reload(self):
        site_config.load.cache_clear()
        site_config._for_environment.cache_clear()

    def config(self, text: str, rel='.config/session-lake/config.toml') -> Path:
        path = self.home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        self.reload()
        return path

    def assert_bad(self, text: str, message: str):
        self.config(text)
        with self.assertRaisesRegex(site_config.ConfigError, message):
            site_config.site()

    def call(self, main, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def sync(self, *argv):
        return self.call(sync_lake.main, '--lake-db', self.lake, '--fts-db', self.fts, '--skip-fts', '--json', *argv)

    def rows(self, sql, *params):
        with closing(sqlite3.connect(self.lake)) as conn:
            return conn.execute(sql, params).fetchall()

    def keys(self):
        return [k for (k,) in self.rows('SELECT session_key FROM sessions ORDER BY 1')]

    def two_archives(self):
        local = AcapFixture(self.share / 'acap' / 'archive.sqlite')
        peer = AcapFixture(self.share / 'acap-received' / 'travel' / 'archive.sqlite')
        local.full_session('s-local', 'alpha', NOW)
        peer.full_session('s-peer', 'alpha', NOW)
        return local, peer

    def tool(self, name: str, body: str):
        path = self.bin / name
        path.write_text(f'#!{sys.executable}\nimport os, pathlib, shutil, sys\na = sys.argv[1:]\n{body}\n')
        path.chmod(0o755)


class LocationTest(SiteTest):
    def test_defaults_without_config(self):
        base = self.share / 'session-lake'
        self.assertEqual(paths.default_lake_db(), base / 'session-lake.sqlite')
        self.assertEqual(paths.default_fts_db(), base / 'session-lake-fts.sqlite')
        self.assertEqual(paths.default_raw_lake_db(), base / 'session-lake-raw.sqlite')
        self.assertEqual(paths.default_llama_swap_url(), 'http://127.0.0.1:8780')
        self.assertEqual(site_config.local_host(), 'old-desk')
        self.assertFalse(base.exists())

    def test_precedence_env_then_config_then_default(self):
        self.config('lake_db = "~/from-config.sqlite"\nllama_swap_url = "http://box:1"')
        self.assertEqual(paths.default_lake_db(), self.home / 'from-config.sqlite')
        self.assertEqual(paths.default_llama_swap_url(), 'http://box:1')
        os.environ['SESSION_LAKE_DB'] = '$HOME/from-env.sqlite'
        self.assertEqual(paths.default_lake_db(), self.home / 'from-env.sqlite')
        self.assertEqual(paths.default_fts_db().name, 'session-lake-fts.sqlite')

    def test_alternate_config_replaces_the_default_one(self):
        self.config('lake_db = "/srv/default.sqlite"')
        other = self.config('lake_db = "/srv/other.sqlite"', 'elsewhere/alt.toml')
        self.assertEqual(paths.default_lake_db(), Path('/srv/default.sqlite'))
        os.environ['SESSION_LAKE_CONFIG'] = str(other)
        self.assertEqual(paths.default_lake_db(), Path('/srv/other.sqlite'))
        os.environ['SESSION_LAKE_CONFIG'] = str(self.home / 'missing.toml')
        with self.assertRaisesRegex(site_config.ConfigError, 'not found'):
            paths.default_lake_db()

    def test_xdg_is_used_for_new_setups_but_never_hides_existing_data(self):
        os.environ.update(XDG_CONFIG_HOME=str(self.home / 'xc'), XDG_DATA_HOME=str(self.home / 'xd'))
        self.assertEqual(paths.default_lake_db(), self.home / 'xd/session-lake/session-lake.sqlite')
        self.config('[hosts]\nlocal = "from-xdg"', 'xc/session-lake/config.toml')
        self.assertEqual(site_config.local_host(), 'from-xdg')

        (self.home / 'xc/session-lake/config.toml').unlink()
        (self.home / 'xc/session-lake').rmdir()
        self.config('[hosts]\nlocal = "from-home"')
        (self.share / 'session-lake').mkdir(parents=True)
        self.assertEqual(site_config.local_host(), 'from-home')
        self.assertEqual(paths.default_lake_db(), self.share / 'session-lake/session-lake.sqlite')

    def test_example_config_is_valid(self):
        self.config((ROOT / 'config.example.toml').read_text())
        self.assertEqual(site_config.canonical_host('OLD-laptop-name'), 'laptop')
        self.assertEqual([s.key for s in site_config.site().ingest_sources], ['misc:0a1b2c3d', 'old-opencode'])


class ValidationTest(SiteTest):
    def test_bad_settings_stop_with_the_key_that_is_wrong(self):
        for text, message in (
            ('lake_db = ', 'not valid TOML'),
            ('lake_dbb = "/x"', 'lake_dbb is not a known setting'),
            ('lake_db = "relative.sqlite"', 'lake_db must be an absolute path'),
            ('lake_db = 3', 'lake_db must be a non-empty string'),
            ('exclude = ["x"]', 'exclude must be a table'),
            ('[exclude]\nfolder = ["x"]', 'exclude.folder is not a known'),
            ('[exclude]\nfolders = "x"', 'must be a list'),
            ('[exclude]\nfolders = ["home/diary"]', 'takes folder names, not paths'),
            ('[hosts]\nlocal = "my:host"', 'hosts.local must be a host name'),
            ('[hosts.aliases]\na = "b"\nb = "c"', "renames 'b'"),
            ('[hosts.aliases]\na = "b"\nA = "c"', 'listed twice'),
            ('[hosts.aliases]\na = 5', 'hosts.aliases.a must be a host name'),
            ('[projects]\nanchors = []', 'must not be empty'),
            ('[backup]\nremote = "mydrive:"', 'dedicated folder'),
            ('[[ingest.sources]]\nstage = "misc"\nkind = "tree"\nhost = "a"', 'needs snapshot and include'),
            ('[[ingest.sources]]\nstage = "misc"\nkind = "zip"\nhost = "a"', 'kind must be one of'),
        ):
            with self.subTest(text=text):
                self.assert_bad(text, message)

    def test_remote_must_be_a_folder_of_its_own(self):
        for good in ('mydrive:lake', 'my drive:a/b', '/mnt/backup/lake', 'mydrive:lake/'):
            self.assertEqual(site_config.check_remote(good), good.rstrip('/'))
        for bad in ('mydrive:', 'mydrive:/', '/', 'lake', 'mydrive:../x', '--config:x', 'mydrive:./'):
            with self.subTest(bad), self.assertRaises(ValueError):
                site_config.check_remote(bad)

    def test_commands_report_a_bad_config_without_a_traceback(self):
        self.config('oops = 1')
        for script in ('lake.archive.sync_lake', 'lake.archive.ingest_all', 'lake.archive.backup_gdrive', 'lake.archive.canonicalize_hosts',
                       'lake.extraction.extract_project', 'lake.site_config'):
            with self.subTest(script):
                proc = subprocess.run([sys.executable, '-B', '-m', script], cwd=ROOT, env=dict(os.environ), capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn('oops is not a known setting', proc.stderr)
                self.assertNotIn('Traceback', proc.stderr)
        self.assertFalse((self.share / 'session-lake').exists())


class PolicyTest(SiteTest):
    def test_generic_defaults(self):
        self.assertTrue(policy.is_excluded_path('/home/user/.SSH/config'))
        self.assertFalse(policy.is_excluded_path('/home/user/diary/x'))
        self.assertEqual(policy.canonical_host(' Some-Box '), 'some-box')
        self.assertEqual([policy.canonical_host(x) for x in (None, '', ' ')], ['unknown'] * 3)
        self.assertEqual(policy.project_name_from_cwd('/home/user/projects/alpha/sub'), 'alpha')

    def test_site_settings(self):
        self.config(SITE)
        for path in ('/home/user/Diary/x', 'C:\\Users\\user\\DIARY\\x', 'file:///home/user/d%69ary', '/home/user/.ssh'):
            self.assertTrue(policy.is_excluded_path(path), path)
        self.assertFalse(policy.is_excluded_path('/home/user/diary-app/x'))
        self.assertEqual(policy.canonical_host('OLD-LAP'), 'lap')
        self.assertEqual(policy.project_name_from_cwd('/x/projects/archive (old)/beta/sub'), 'beta')

    def test_artifacts_of_excluded_sessions_are_dropped(self):
        self.config(SITE)
        archive = AcapFixture(self.home / 'a.sqlite')
        for sid, folder in (('private', 'diary'), ('open', 'projects/alpha')):
            archive.put(sid, sid, 'session', 0, {'directory': f'/home/user/{folder}'})
            archive.put(sid, 'mem', 'memory', 1, {'name': 'MEMORY.md', 'text': f'{sid} text'})
        self.assertEqual([a.content_text for a in parse_acap_artifacts(archive.path, host='h')], ['open text'])


class DiscoveryTest(SiteTest):
    def test_hosts_and_labels(self):
        self.two_archives()
        AcapFixture(self.share / 'acap-received/travel/replica/archive.sqlite')
        self.assertEqual([(a.host, a.label) for a in site_config.acap_archives()],
                         [('old-desk', 'old-desk'), ('travel', 'travel'), ('travel', 'travel-1')])
        self.config(SITE)
        found = site_config.acap_archives()
        self.assertEqual([(a.host, a.label) for a in found], [('desk', 'desk'), ('lap', 'lap'), ('lap', 'lap-1')])
        # Naming an archive explicitly gives it the same identity as finding it.
        self.assertEqual([sync_lake.host_for_archive(a.path) for a in found], [a.host for a in found])

    def test_configured_locations_are_used_and_must_exist(self):
        AcapFixture(self.home / 'in/peer-x/archive.sqlite')
        self.config(f'[acap]\nreceived = "{self.home}/in"')
        found = site_config.acap_archives()
        self.assertEqual([a.host for a in found], ['peer-x'])
        self.assertEqual(sync_lake.host_for_archive(found[0].path), 'peer-x')
        self.config(f'[acap]\narchive = "{self.home}/typo.sqlite"')
        code, _, err = self.sync()
        self.assertEqual(code, 2)
        self.assertIn('typo.sqlite', err)
        self.assertFalse(self.lake.exists())


class LakeAgreementTest(SiteTest):
    def synced(self):
        """A lake synced under SITE, with the settings recorded."""
        archives = self.two_archives()
        self.config(SITE)
        self.assertEqual(self.sync()[0], 0)
        self.assertEqual(self.keys(), ['claude:desk:s-local', 'claude:lap:s-peer'])
        return archives

    def forget_policy(self):
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.execute('DELETE FROM compaction_meta WHERE key = ?', (site_config.POLICY_KEY,))

    def assert_refused(self, message, *argv):
        before = self.lake.read_bytes()
        for extra in ((), ('--dry-run',)):
            code, out, err = self.sync(*argv, *extra)
            self.assertEqual((code, out), (2, ''))
            self.assertIn(message, err)
        self.assertEqual(self.lake.read_bytes(), before)

    def test_new_user_needs_no_config(self):
        self.two_archives()
        for new in (2, 0):
            code, out, _ = self.sync()
            self.assertEqual((code, json.loads(out)['ingest']['sessions_new']), (0, new))

    def test_losing_the_config_stops_the_sync(self):
        self.synced()
        (self.home / '.config/session-lake/config.toml').unlink()
        self.reload()
        self.assert_refused("this machine was 'desk' and is now 'old-desk'")
        self.assert_refused("peer 'travel' was filed under 'lap'")
        self.assert_refused('no longer excluded: diary')
        self.assert_refused('anchors changed')

    def test_lake_from_before_settings_needs_explicit_sections(self):
        self.synced()
        self.forget_policy()
        self.config(SITE.replace('[exclude]\nfolders = ["Diary"]\n', ''))
        self.assert_refused('no [exclude] section')
        self.config(SITE)
        code, out, _ = self.sync()
        report = json.loads(out)
        self.assertEqual((code, report['ingest']), (0, {'sessions_new': 0, 'sessions_updated': 0, 'artifacts_new': 0}))
        self.assertEqual(len(self.rows('SELECT 1 FROM compaction_meta WHERE key = ?', site_config.POLICY_KEY)), 1)

    def test_loosening_needs_acceptance_once_and_tightening_needs_none(self):
        self.synced()
        self.config(SITE.replace('"Diary"', '"Diary", "Taxes"'))
        self.assertEqual(self.sync()[0], 0)
        self.config(SITE)
        self.assert_refused('no longer excluded: taxes')
        self.assertEqual(self.sync('--accept-site-policy')[0], 0)
        self.assertEqual(self.sync()[0], 0)

    def test_alias_for_a_known_host_needs_renaming_first(self):
        self.synced()
        self.config(SITE.replace('"lap"', '"laptop"').replace('[hosts.aliases]', '[hosts.aliases]\nlap = "laptop"'))
        self.assert_refused("run python3 -B -m lake.archive.canonicalize_hosts first")
        self.assert_refused("run python3 -B -m lake.archive.canonicalize_hosts first", '--accept-site-policy')
        self.assertEqual(self.call(canonicalize_hosts.main, '--lake-db', self.lake, '--apply')[0], 0)
        code, out, _ = self.sync()
        self.assertEqual((code, json.loads(out)['ingest']['sessions_new']), (0, 0))
        self.assertEqual(self.keys(), ['claude:desk:s-local', 'claude:laptop:s-peer'])

    def test_same_session_from_two_hosts(self):
        _, peer = self.synced()
        peer.full_session('s-new', 'alpha', NOW)
        peer.full_session('s-local', 'alpha', NOW)
        self.assert_refused("s-local is already filed under host 'desk' and now arrives as 'lap'")
        self.config(SITE.replace('local = "desk"', 'local = "desk"\ndistinct = ["desk", "lap"]'))
        code, out, _ = self.sync()
        self.assertEqual((code, json.loads(out)['ingest']['sessions_new']), (0, 2))
        self.assertEqual(self.sync()[0], 0)

    def test_site_config_check_is_read_only(self):
        self.synced()
        before = self.lake.read_bytes()
        self.assertEqual(self.call(site_config.main, '--lake-db', self.lake)[0], 0)
        self.config('')
        code, _, err = self.call(site_config.main, '--lake-db', self.lake)
        self.assertEqual(code, 2)
        self.assertIn('do not match', err)
        self.assertEqual(self.call(site_config.main, '--lake-db', self.home / 'none.sqlite')[0], 2)
        self.assertFalse((self.home / 'none.sqlite').exists())
        self.assertEqual(self.lake.read_bytes(), before)


class CanonicalizeTest(SiteTest):
    def setUp(self):
        super().setUp()
        self.config('[hosts]\nlocal = "old-lap"\ndistinct = ["old-lap", "lap"]\n[exclude]\n'
                    '[projects]\nanchors = ["archive (old)", "projects"]')
        self.old = AcapFixture(self.share / 'acap' / 'archive.sqlite')
        self.new = AcapFixture(self.share / 'acap-received' / 'lap' / 'archive.sqlite')
        self.new.full_session('other', 'alpha', NOW)
        self.old.full_session('parent', 'alpha', NOW)
        self.old.full_session('child', 'alpha', NOW)
        self.old.put('child', 'child', 'session', 0, {'directory': '/srv/projects/alpha', 'parent_id': 'parent'})
        self.assertEqual(self.sync()[0], 0)
        self.config(SITE.replace('local = "desk"', 'local = "lap"'))

    def run_tool(self, *argv):
        return self.call(canonicalize_hosts.main, '--lake-db', self.lake, *argv)

    def test_plan_changes_nothing(self):
        before = self.lake.read_bytes()
        code, out, _ = self.run_tool()
        self.assertEqual(code, 0)
        self.assertIn('host old-lap -> lap', out)
        self.assertIn('3 sessions: 2 to rename', out)
        self.assertEqual(self.lake.read_bytes(), before)

    def assert_collision(self, message):
        with closing(sqlite3.connect(self.lake)) as conn:
            before = list(conn.iterdump())
            for argv in ((), ('--apply',)):
                code, _, err = self.run_tool(*argv)
                self.assertEqual(code, 2)
                self.assertIn(message, err)
            self.assertEqual(list(conn.iterdump()), before)

    def test_divergent_copies_of_equal_length_are_refused(self):
        self.config('[hosts]\nlocal = "old-lap"\ndistinct = ["old-lap", "lap"]\n[exclude]\n'
                    '[projects]\nanchors = ["archive (old)", "projects"]')
        for archive, text in ((self.old, 'one ending'), (self.new, 'another ending')):
            archive.full_session('both', 'alpha', NOW)
            archive.message('both', 9, text, NOW)
        self.assertEqual(self.sync()[0], 0)
        self.config(SITE.replace('local = "desk"', 'local = "lap"'))
        self.assert_collision('sessions claude:lap:both and claude:old-lap:both')

    def test_artifact_and_link_collisions_are_refused(self):
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            columns = 'harness, artifact_kind, name, content_text, content_sha256, source_origin'
            conn.execute(f"INSERT INTO harness_artifacts (host, {columns}) SELECT 'lap', {columns} "
                         "FROM harness_artifacts WHERE host = 'old-lap' LIMIT 1")
        self.assert_collision("artifacts #")
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.execute('DELETE FROM harness_artifacts')
            conn.execute("INSERT INTO session_links VALUES ('claude:lap:parent', 'claude:lap:child', 'subagent', 'c1')")
        with closing(sqlite3.connect(self.lake)) as conn:
            before = list(conn.iterdump())
            code, _, err = self.run_tool('--apply')
            self.assertEqual((code, list(conn.iterdump())), (2, before))
            self.assertIn('UNIQUE constraint failed', err)

    def test_plan_is_made_under_the_write_lock(self):
        def plan(conn, real=canonicalize_hosts.make_plan):
            with closing(sqlite3.connect(self.lake, timeout=0)) as other:
                with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                    other.execute('DELETE FROM sessions')
            return real(conn)
        with mock.patch.object(canonicalize_hosts, 'make_plan', plan):
            self.assertEqual(self.run_tool('--apply')[::2], (0, ''))

    def test_apply_moves_every_reference_and_is_repeatable(self):
        code, _, err = self.run_tool('--apply')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(self.keys(), ['claude:lap:child', 'claude:lap:other', 'claude:lap:parent'])
        self.assertEqual(self.rows("SELECT root_session_key, nesting_depth FROM sessions WHERE native_id = 'child'"),
                         [('claude:lap:parent', 1)])
        with closing(sqlite3.connect(self.lake)) as conn:
            self.assertEqual([line for line in conn.iterdump()
                              if 'claude:old-lap:' in line and 'fts_stale_sessions' not in line], [])
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
        for table in ('turns', 'blocks', 'tool_invocations', 'session_compaction'):
            self.assertEqual(self.rows(f'SELECT COUNT(*) FROM {table} WHERE session_key NOT IN (SELECT session_key FROM sessions)'), [(0,)])
        self.assertEqual(self.rows('SELECT DISTINCT host FROM harness_artifacts'), [('lap',)])
        self.assertIn('nothing was changed', self.run_tool('--apply')[1])
        code, out, _ = self.sync()
        self.assertEqual((code, json.loads(out)['ingest']['sessions_new']), (0, 0))

    def test_failure_rolls_back(self):
        with closing(sqlite3.connect(self.lake)) as conn:
            before = list(conn.iterdump())
        with mock.patch.object(canonicalize_hosts, 'record_policy', side_effect=sqlite3.OperationalError('disk')):
            self.assertEqual(self.run_tool('--apply')[0], 2)
        # Renaming does not smuggle in a lost exclusion either.
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.execute("UPDATE compaction_meta SET value = REPLACE(value, '\".gnupg\"', '\".gnupg\", \"taxes\"')")
        code, _, err = self.run_tool('--apply')
        self.assertEqual(code, 2)
        self.assertIn('taxes', err)
        with closing(sqlite3.connect(self.lake)) as conn, conn:
            conn.execute("UPDATE compaction_meta SET value = REPLACE(value, ', \"taxes\"', '')")
            self.assertEqual(list(conn.iterdump()), before)

    def test_missing_lake_is_not_created(self):
        self.assertEqual(self.call(canonicalize_hosts.main, '--lake-db', self.home / 'none.sqlite')[0], 2)
        self.assertFalse((self.home / 'none.sqlite').exists())


class BackupTest(SiteTest):
    def setUp(self):
        super().setUp()
        self.two_archives()
        self.config(SITE)
        self.assertEqual(self.sync()[0], 0)
        self.remote = self.home / 'remote'
        self.tool('zstd', "shutil.copyfile(a[4], a[6]); os.unlink(a[4])")
        self.tool('rclone', f"d = pathlib.Path({str(self.remote)!r}, a[4].replace(':', '/'))\n"
                            "d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(a[3], d)")

    def backup(self, *argv):
        return self.call(backup_gdrive.main, '--lake-db', self.lake, *argv)

    def uploaded(self):
        return sorted(p.relative_to(self.remote).as_posix() for p in self.remote.rglob('*') if p.is_file())

    def test_no_destination_uploads_nothing(self):
        code, _, err = self.backup()
        self.assertEqual(code, 2)
        self.assertIn('no destination', err)
        self.assertEqual(self.uploaded(), [])

    def test_uploads_only_below_the_configured_folder(self):
        status = self.home / 'STATUS.md'
        status.write_text('ok')
        self.config(SITE + f'[backup]\nremote = "mydrive:lake"\nstatus_file = "{status}"')
        code, plan, _ = self.backup('--dry-run')
        self.assertEqual((code, self.uploaded(), len(plan.splitlines())), (0, [], 4))
        self.assertEqual(self.backup()[0], 0)
        self.assertEqual(self.uploaded(), [
            'mydrive/lake/STATUS.md', 'mydrive/lake/acap/desk.archive.sqlite.zst',
            'mydrive/lake/acap/lap.archive.sqlite.zst', 'mydrive/lake/manifest.json',
            'mydrive/lake/session-lake.sqlite.zst'])
        with closing(sqlite3.connect(self.remote / 'mydrive/lake/session-lake.sqlite.zst')) as copy:
            self.assertEqual(copy.execute('SELECT COUNT(*) FROM sessions').fetchone(), (2,))
        self.assertEqual([p.name for p in self.home.glob('.backup-tmp-*')], [])

    def test_name_clash_and_failed_upload(self):
        AcapFixture(self.share / 'acap-received' / 'desk' / 'archive.sqlite')
        code, _, err = self.backup('--remote', 'mydrive:lake')
        self.assertEqual(code, 2)
        self.assertIn('overwrite each other as: desk', err)
        self.assertEqual(self.uploaded(), [])
        (self.share / 'acap-received' / 'desk' / 'archive.sqlite').unlink()
        self.tool('rclone', 'sys.exit(3)')
        self.assertEqual(self.backup('--remote', 'mydrive:lake')[0], 2)
        self.assertEqual([p.name for p in self.home.glob('.backup-tmp-*')], [])

    def test_manifest_describes_the_snapshot_even_if_a_writer_commits(self):
        connect = sqlite3.connect
        lake = self.lake

        def commit_note(name):
            with closing(connect(lake)) as db, db:
                db.execute("INSERT INTO harness_artifacts "
                           "(harness, host, artifact_kind, name, content_sha256, source_origin) "
                           "VALUES ('demo','host','note',?,?,'test')", (name, name))

        class LiveSource(sqlite3.Connection):
            def backup(self, *args, **kwargs):
                # Deterministic commits on both sides of the real SQLite copy.
                commit_note('before-copy')
                super().backup(*args, **kwargs)
                commit_note('after-copy')

        def open_db(database, *args, **kwargs):
            if database == lake.as_uri() + '?mode=ro':
                kwargs['factory'] = LiveSource
            return connect(database, *args, **kwargs)

        with mock.patch.object(sqlite3, 'connect', open_db):
            code, _, err = self.backup('--remote', 'mydrive:lake')
        self.assertEqual(code, 0, err)
        folder = self.remote / 'mydrive/lake'
        counts = json.loads((folder / 'manifest.json').read_text())['lake_counts']
        with closing(sqlite3.connect(folder / 'session-lake.sqlite.zst')) as copied:
            self.assertEqual(copied.execute("SELECT name FROM harness_artifacts WHERE name LIKE '%-copy'").fetchall(),
                             [('before-copy',)])
            self.assertEqual(counts['harness_artifacts'], copied.execute('SELECT count(*) FROM harness_artifacts').fetchone()[0])
        with closing(connect(lake)) as live:
            self.assertEqual(live.execute('SELECT count(*) FROM harness_artifacts').fetchone()[0],
                             counts['harness_artifacts'] + 1)


class IngestTest(SiteTest):
    def ingest(self, *argv):
        return self.call(ingest_all.main, '--db', self.lake, *argv)

    def restic(self, body):
        self.tool('restic', body)
        self.config(SITE + '[ingest]\nrestic_repo = "/repo"\nrestic_password_file = "/pw"\n' + """
[[ingest.sources]]
stage = "misc"
kind = "tree"
host = "old-lap"
snapshot = "abc123"
include = ["*.jsonl"]
""")

    FAKE = r'''
if "snapshots" in a: print("[]")
elif "restore" in a:
    d = pathlib.Path(a[a.index("--target") + 1], ".claude/projects/alpha"); d.mkdir(parents=True)
    (d / "s1.jsonl").write_text('{"type":"user","sessionId":"s1","cwd":"/srv/projects/alpha","uuid":"u1","message":{"role":"user","content":"hello"}}\n')
'''

    def test_without_config_only_acap_is_ingested(self):
        self.two_archives()
        keep = self.home / '.staging'
        keep.mkdir()
        self.assertEqual(self.ingest()[0], 0)
        self.assertEqual(self.keys(), ['claude:old-desk:s-local', 'claude:travel:s-peer'])
        self.assertTrue(keep.is_dir())
        self.assertEqual([p.name for p in self.home.glob('.staging-*')], [])
        self.assertEqual(self.ingest('--stages', 'live')[0], 2)

    def test_configured_snapshot_runs_once(self):
        self.restic(self.FAKE)
        self.assertEqual(self.ingest()[0], 0)
        self.assertEqual(self.keys(), ['claude:lap:s1'])
        self.assertIn(('misc:abc123',), self.rows("SELECT source_path FROM sources WHERE source_origin = 'stage'"))
        self.assertIn('[skip] misc:abc123', self.ingest('--stages', 'misc')[1])

    def test_failed_restore_is_not_marked_done(self):
        self.restic('sys.stderr.write("wrong password"); sys.exit(1)')
        code, _, err = self.ingest('--stages', 'misc')
        self.assertEqual(code, 2)
        self.assertIn('wrong password', err)
        self.assertEqual(self.rows("SELECT * FROM sources WHERE source_origin = 'stage'"), [])

    def test_local_database_is_read_but_never_removed(self):
        db = self.home / 'old.db'
        sqlite3.connect(db).close()
        self.config(f'[[ingest.sources]]\nstage = "extras"\nkind = "vault-db"\nhost = "lap"\npath = "{db}"')
        self.assertEqual(self.ingest()[0], 0)
        self.assertTrue(db.is_file())

    def test_refuses_a_lake_with_other_settings(self):
        self.restic(self.FAKE)
        self.assertEqual(self.ingest()[0], 0)
        self.config('')
        before = self.lake.read_bytes()
        code, _, err = self.ingest()
        self.assertEqual(code, 2)
        self.assertIn('no longer excluded', err)
        self.assertEqual(self.lake.read_bytes(), before)

    def test_windows_stage_needs_a_host(self):
        self.assertEqual(self.ingest('--stages', 'windows', '--windows-user-root', self.home)[0], 2)
        self.assertFalse(self.lake.exists())
        self.assertEqual(self.ingest('--stages', 'windows', '--windows-user-root', self.home, '--windows-host', 'pc')[0], 0)
        self.assertEqual(self.rows("SELECT source_path, host FROM sources"), [('offline_windows:pc', 'pc')])


class CodexZstdTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('zstd'), 'needs the zstd command to make the fixture')
    def test_decompresses_on_every_supported_python(self):
        packed = subprocess.run(['zstd', '-cq'], input=b'{"a": 1}', capture_output=True, check=True).stdout
        self.assertEqual(codex._unzstd(packed), b'{"a": 1}')
        with mock.patch.dict(sys.modules, {'compression': None}):
            self.assertEqual(codex._unzstd(packed), b'{"a": 1}')


class ExtractTest(SiteTest):
    def run_extract(self, *argv):
        return self.call(extract_project.main, '--name', 'demo', '--projects', 'alpha', '--lake-db', self.lake, *argv)

    def test_models_come_from_flags_or_config(self):
        self.assertIn('set --draft-model', self.run_extract()[2])
        self.assertIn('must differ', self.run_extract('--draft-model', 'a', '--audit-model', 'a')[2])
        self.config('[extract]\ndraft_model = "a"\naudit_model = "b"')
        self.assertIn('lake DB missing', self.run_extract()[2])

    def test_specs(self):
        ok = {'name': 'demo', 'projects': ['alpha']}
        self.assertIsNone(extract_project.check_specs([ok]))
        self.assertIsNone(extract_project.check_specs([{**ok, 'chief_query': 'x', 'chief_projects': ['lead']}]))
        for bad in ({'name': '..'}, {'name': '../x'}, {'name': '_work'}, {'name': ''}, {'projects': 'alpha'},
                    {'projects': []}, {'chief_query': 'x'}, {'chief_projects': 'lead'}):
            with self.subTest(bad):
                self.assertIsNotNone(extract_project.check_specs([{**ok, **bad}]))

    def test_chief_projects_reach_the_dossier_builder(self):
        spec = {'name': 'demo', 'projects': ['alpha'], 'chief_query': 'x', 'chief_projects': ['lead', 'ops']}
        failed = mock.Mock(returncode=1, stderr='stop', stdout='')
        with mock.patch.object(extract_project.subprocess, 'run', return_value=failed) as run:
            with self.assertRaises(RuntimeError):
                extract_project.run_build_dossier(spec, self.home, self.lake, self.fts)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index('--chief-projects') + 1:], ['lead', 'ops'])


if __name__ == '__main__':
    unittest.main()
