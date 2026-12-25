#!/usr/bin/env python3
"""Tests for ./demo, its sample data and the bin/lake launcher."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from eval import applied_bench

ROOT = Path(__file__).resolve().parents[1]


def snapshot(root: Path) -> dict[str, bytes]:
    skip = {'.git', '__pycache__'}
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*')
            if p.is_file() and not skip.intersection(p.relative_to(root).parts)}


class DemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.home, self.tmp = self.dir / 'home', self.dir / 'tmp'
        self.home.mkdir()
        self.tmp.mkdir()
        # Settings that would send the demo to a real lake or proxy if it did not ignore them.
        self.env = {
            'HOME': str(self.home), 'PATH': os.environ['PATH'], 'TMPDIR': str(self.tmp), 'PYTHONDONTWRITEBYTECODE': '1',
            'SESSION_LAKE_DB': str(self.dir / 'real.sqlite'), 'SESSION_LAKE_FTS_DB': str(self.dir / 'real-fts.sqlite'),
            'LLAMA_SWAP_URL': 'http://127.0.0.1:1', 'http_proxy': 'http://127.0.0.1:1',
        }

    def demo(self, root=ROOT):
        return subprocess.run([sys.executable, str(root / 'demo')], cwd=self.dir, env=self.env,
                              capture_output=True, encoding='utf-8', timeout=120)

    def test_passes_and_leaves_nothing_behind(self):
        before = snapshot(ROOT)
        done = self.demo()
        self.assertEqual((done.returncode, done.stderr), (0, ''), done.stdout + done.stderr)
        for expected in ('1 new session', 'duplicate-orders#6', 'PASS: ', 'FAIL: ', 'duplicate-orders#99]',
                         'The next turn already answers it', 'Calculated verdict: unproven', 'D | Held.',
                         'T | Ran 4 tests. OK', 'local tool result confirms four tests passed', 'VERDICT: KEEP', 'DEMO PASSED'):
            self.assertIn(expected, done.stdout)
        self.assertEqual(snapshot(ROOT), before)
        self.assertEqual(sorted(p.relative_to(self.dir).as_posix() for p in self.dir.rglob('*')), ['home', 'tmp'])

    def test_a_wrong_result_fails_and_still_cleans_up(self):
        copy = self.dir / 'copy with spaces'
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        shutil.copy(copy / 'examples/demo/answer-grounded.md', copy / 'examples/demo/answer-invented-citation.md')
        done = self.demo(copy)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn('DEMO FAILED: exit code 0, expected 1', done.stderr)
        self.assertNotIn('DEMO PASSED', done.stdout)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_sample_reports_match_the_shipped_cases(self):
        shipped = {c['id']: c for c in json.loads(applied_bench.DEFAULT_CASES.read_text(encoding='utf-8'))}
        for name in ('baseline', 'variant'):
            report = json.loads((ROOT / f'examples/demo/bench-{name}.json').read_text(encoding='utf-8'))
            self.assertEqual(report['summary'], applied_bench.summarize(report['results']))
            for row in report['results']:
                with self.subTest(name, case=row['id']):
                    self.assertEqual(row['is_control'], shipped[row['id']]['is_control'])
                    self.assertEqual(row['words'], len(row['answer'].split()))


class LauncherTests(unittest.TestCase):
    def lake(self, *args, lake=ROOT / 'bin/lake', python=sys.executable):
        env = {'PATH': os.environ['PATH'], 'HOME': '/nonexistent', 'LAKE_PYTHON': python, 'PYTHONDONTWRITEBYTECODE': '1'}
        return subprocess.run([str(lake), *args], env=env, capture_output=True, encoding='utf-8', timeout=60)

    def test_every_command_is_reachable(self):
        for args, expected in [
            (['sync', '--help'], '--acap-db'), (['workload', 'list'], 'project-handoff@'),
            (['bench', '--help'], '--judge-model'), (['search', '--help'], '--rerank'),
        ]:
            with self.subTest(args):
                done = self.lake(*args)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(expected, done.stdout)
                if '--help' in args:
                    self.assertIn(f'usage: lake {args[0]} ', done.stdout)

    def test_works_through_a_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / 'lake'
            link.symlink_to(ROOT / 'bin/lake')
            self.assertEqual(self.lake('workload', 'list', lake=link).returncode, 0)

    def test_launcher_uses_checkout_modules_and_caller_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / 'lake.py').write_text('raise AssertionError("wrong lake")')
            (cwd / 'eval.py').write_text('raise AssertionError("wrong eval")')
            for name in ('baseline', 'variant'):
                shutil.copy(ROOT / f'examples/demo/bench-{name}.json', cwd / f'{name}.json')
            for args, marker in [
                (['workload', 'list'], 'project-handoff@'),
                (['bench', '--compare', 'baseline.json', 'variant.json'], 'VERDICT: KEEP'),
            ]:
                result = subprocess.run([ROOT / 'bin/lake', *args], cwd=cwd, capture_output=True, text=True,
                                        env={'HOME': tmp, 'PATH': os.environ['PATH'], 'LAKE_PYTHON': sys.executable})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(marker, result.stdout)

    def test_an_old_python_is_refused_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / 'python'
            old.write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
            old.chmod(0o755)
            done = self.lake('workload', 'list', python=str(old))
        self.assertEqual(done.returncode, 2)
        self.assertIn('needs Python 3.11', done.stderr)


if __name__ == '__main__':
    unittest.main()
