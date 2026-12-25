#!/usr/bin/env python3
"""Unit tests for applied_bench.py, the shipped cases and the eval-harvest workload.

Uses a mock server on a loopback port, synthetic reports and a synthetic lake.
"""
from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from eval import applied_bench as ab
from lake.extraction import run_workload as rw
from tests.test_run_workload import CORRECTION, LATER, WorkloadTestCase

KEY_VAR = 'TEST_BENCH_KEY'
KEY = 'not-a-real-key-4f1c'


def row(case_id, score, *, passed=None, control=False, bloat=False, reason='because'):
    return {'id': case_id, 'is_control': control, 'words': 10, 'answer': 'text',
            'verdict': {'pass': score == 2 if passed is None else passed, 'score': score,
                        'ceremony_bloat': bloat, 'reason': reason}}


def report(*rows, model='cand', judge='judge', skill=None):
    return {'candidate_model': model, 'judge_model': judge, 'skill': skill, 'summary': {}, 'results': list(rows)}


def ids(cases):
    return [c['id'] for c in cases]


def run_main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = ab.main([str(a) for a in argv])
        except SystemExit as exc:  # argparse usage errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, data):
        path = self.dir / name
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding='utf-8')
        return path


class ParseJudgeJsonTests(unittest.TestCase):
    GOOD = '{"pass": true, "score": 2, "ceremony_bloat": false, "reason": "ok"}'

    def test_accepted_shapes(self):
        expected = {'pass': True, 'score': 2, 'ceremony_bloat': False, 'reason': 'ok'}
        for name, raw in [
            ('plain', self.GOOD),
            ('fenced', f'```json\n{self.GOOD}\n```'),
            ('bare fence', f'```\n{self.GOOD}\n```'),
            ('leading prose', f'Here is my verdict:\n{self.GOOD}'),
            ('prose and fence', f'Verdict below.\n```json\n{self.GOOD}\n```\nDone.'),
        ]:
            with self.subTest(name):
                self.assertEqual(ab.parse_judge_json(raw), expected)

    def test_unusable_judgments_require_rejudging(self):
        for patch in [{'pass': False}, {'pass': ['yes']}, {'score': 3}, {'score': 2.1}, {'score': True},
                      {'ceremony_bloat': 'maybe'}, {'reason': ' '}, {'reason': ['ok']}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                ab.parse_judge_json(json.dumps(json.loads(self.GOOD) | patch))
        for raw in ['{}', '[]', '{"pass":true,"score":2}']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ab.parse_judge_json(raw)

    def test_string_false_is_not_a_pass(self):
        verdict = ab.parse_judge_json('{"pass": "false", "score": "1", "ceremony_bloat": "True", "reason": "partial"}')
        self.assertEqual((verdict['pass'], verdict['score'], verdict['ceremony_bloat']), (False, 1, True))

    def test_malformed_raises(self):
        for raw in ('', 'no json here', '{"pass": true, "score":', '{"pass": tru}', '{"score": "high"}'):
            with self.subTest(raw), self.assertRaises(ValueError):
                ab.parse_judge_json(raw)


class CompareTests(TempDirTestCase):
    KEEP = (report(row('a', 1), row('b', 2), row('c', 0), row('ctrl', 2, control=True)),
            report(row('a', 2), row('b', 2), row('c', 1), row('ctrl', 2, control=True)))
    MIXED = (report(row('a', 1), row('b', 2), row('ctrl', 2, control=True)),
             report(row('a', 2), row('b', 0, reason='lost it'), row('ctrl', 2, control=True)))
    CONTROL = (report(row('a', 1), row('b', 0), row('ctrl', 2, control=True)),
               report(row('a', 2), row('b', 2), row('ctrl', 1, control=True, bloat=True)))
    RETIRE = (report(row('a', 1), row('b', 2), row('ctrl', 2, control=True)),
              report(row('a', 1), row('b', 1), row('ctrl', 2, control=True)))

    def compare_cli(self, pair, *extra):
        """Run --compare with every network call turned into a failure."""
        base, var = self.write('base.json', pair[0]), self.write('var.json', pair[1])
        with mock.patch.object(ab.urllib.request, 'urlopen', side_effect=AssertionError('network call')):
            return run_main('--compare', base, var, *extra)

    def test_scenarios_in_every_format(self):
        for name, pair, verdict, better, worse, shifted, same, control in [
            ('keep', self.KEEP, 'KEEP', ['a'], [], ['c'], ['b', 'ctrl'], (1, 1)),
            ('mixed', self.MIXED, 'MIXED / INVESTIGATE', ['a'], ['b'], [], ['ctrl'], (1, 1)),
            ('control', self.CONTROL, 'MIXED / INVESTIGATE', ['a', 'b'], ['ctrl'], [], [], (1, 0)),
            ('retire', self.RETIRE, 'RETIRE / NO GAIN', [], ['b'], [], ['a', 'ctrl'], (1, 1)),
        ]:
            with self.subTest(name, format='json'):
                code, out, _ = self.compare_cli(pair, '--format', 'json')
                data = json.loads(out)
                self.assertEqual((code, data['verdict']), (0, verdict))
                self.assertEqual(
                    [ids(data[k]) for k in ('improvements', 'regressions', 'score_shifts', 'unchanged')],
                    [better, worse, shifted, same])
                self.assertEqual((data['control_pass']['baseline'], data['control_pass']['variant']), control)
                self.assertEqual(data, ab.compare_reports(*pair))

            for fmt, tick, headline in [
                ('text', '', f'=== VERDICT: {verdict} ==='),
                ('markdown', '`', f'### Verdict: {verdict}'),
            ]:
                with self.subTest(name, format=fmt):
                    code, out, _ = self.compare_cli(pair, '--format', fmt)
                    self.assertEqual(code, 0)
                    self.assertEqual(out.splitlines()[0], headline)
                    self.assertEqual(self.listed(out, 'Improvements', tick), better)
                    self.assertEqual(self.listed(out, 'Regressions', tick), worse)
                    self.assertEqual(self.listed(out, 'Score-only shifts', tick), shifted)
                    self.assertEqual(self.listed(out, 'Unchanged', tick), same)

    def listed(self, out, title, tick):
        """Case ids printed under one heading, checked against the count in that heading."""
        lines = out.splitlines()
        start = next(i for i, line in enumerate(lines) if line.strip('*').startswith(title))
        found = []
        for line in lines[start + 1:]:
            if line.startswith('- '):
                found.append(line.split()[1].strip(tick or None))
            elif line:
                break
        self.assertTrue(lines[start].strip('*').endswith(f': {len(found)}'), lines[start])
        return found

    def test_totals(self):
        result = ab.compare_reports(*self.CONTROL)
        self.assertEqual(result['pass'], {'baseline': 1, 'variant': 2, 'out_of': 3, 'delta': 1, 'delta_pp': 33.3})
        self.assertEqual(result['control_pass'],
                         {'baseline': 1, 'variant': 0, 'out_of': 1, 'delta': -1, 'delta_pp': -100.0})
        self.assertEqual((result['score']['baseline'], result['score']['variant'], result['score']['out_of']), (3, 5, 6))
        self.assertEqual((result['ceremony_bloat']['baseline'], result['ceremony_bloat']['variant']), (0, 1))

    def test_control_regression_is_visible(self):
        _, text, _ = self.compare_cli(self.CONTROL)
        self.assertIn('control case regressed: ctrl', text)
        self.assertIn('Control pass rate  1/1 -> 0/1  (-100.0 pp)', text)
        self.assertIn('- ctrl [control] 2/2 -> 1/2: because', text)
        self.assertIn('newly flagged for ceremony bloat: ctrl', text)
        _, markdown, _ = self.compare_cli(self.CONTROL, '--format', 'markdown')
        self.assertIn('| Control pass rate | 1/1 | 0/1 | -100.0 pp |', markdown)

    def test_verdict_edges(self):
        def verdict(before, after):
            return ab.compare_reports(report(*before), report(*after))['verdict']

        self.assertEqual(verdict([row('a', 0)], [row('a', 1)]), ab.KEEP)  # score gain alone
        self.assertEqual(verdict([row('a', 1)], [row('a', 1)]), ab.RETIRE)
        self.assertEqual(verdict([row('a', 1)], [row('a', 0)]), ab.RETIRE)
        # One more pass, but the other cases lost more score than it gained.
        self.assertEqual(verdict([row('a', 1), row('b', 1), row('c', 1)],
                                 [row('a', 2), row('b', 0), row('c', 0)]), ab.MIXED)
        # One control lost and another gained: no net change, still a control regression.
        self.assertEqual(verdict([row('a', 2, control=True), row('b', 1, control=True)],
                                 [row('a', 1, control=True), row('b', 2, control=True)]), ab.MIXED)

    def test_only_shared_cases_count(self):
        result = ab.compare_reports(report(row('a', 2), row('old', 2)), report(row('new', 0), row('a', 2)))
        self.assertEqual((result['cases_compared'], result['pass']['out_of']), (1, 1))
        warnings = '\n'.join(result['warnings'])
        self.assertIn('only in the baseline: old', warnings)
        self.assertIn('only in the variant: new', warnings)
        self.assertIn('no control cases', warnings)

    def test_untrustworthy_comparisons_warn(self):
        ctrl = row('ctrl', 2, control=True)
        self.assertIn('without fingerprints', ' '.join(ab.compare_reports(*self.KEEP)['warnings']))
        result = ab.compare_reports(
            report(row('a', 0, reason='judge_parse_error: bad'), ctrl),
            report(row('a', 2), ctrl, judge='another', model='bigger', skill='s.md'))
        warnings = '\n'.join(result['warnings'])
        for expected in ('unreadable in the baseline', '--rejudge-errors', 'judge models differ', 'both the model and the skill'):
            self.assertIn(expected, warnings)
        self.assertEqual(result['verdict'], ab.MIXED)

    def test_parse_errors_never_decide_keep_or_retire(self):
        bad = report(row('a', 0, reason='judge_parse_error: no response'))
        good = report(row('a', 2))
        for pair in [(bad, good), (good, bad), (bad, bad)]:
            self.assertEqual(ab.compare_reports(*pair)['verdict'], ab.MIXED)
        extra = row('z', 0, control=True, reason='judge_parse_error: unreadable')
        result = ab.compare_reports(report(row('a', 0)), report(row('a', 2), extra))
        self.assertEqual(result['verdict'], ab.MIXED)
        self.assertEqual(result['cases_compared'], 1)
        self.assertIn('unreadable in the variant: z', ' '.join(result['warnings']))

    def test_unknown_or_changed_judge_blocks_adoption(self):
        before, after = self.KEEP
        for changes in [({'judge_model': None}, {'judge_model': None}),
                        ({'judge_sha256': 'a' * 64}, {'judge_sha256': 'b' * 64}),
                        ({}, {'judge_sha256': 'b' * 64})]:
            result = ab.compare_reports(before | changes[0], after | changes[1])
            self.assertEqual(result['verdict'], ab.MIXED)
            self.assertIn('judge', result['verdict_reason'])

    def test_saved_false_does_not_become_a_pass(self):
        saved = row('a', 0, passed='false', control='false', bloat='false')
        result = ab.compare_reports(report(row('a', 0)), report(saved))
        self.assertEqual(result['pass']['variant'], 0)
        self.assertEqual(result['control_pass']['out_of'], 0)
        self.assertEqual(result['ceremony_bloat']['variant'], 0)
        self.assertEqual(result['verdict'], ab.RETIRE)
        for bad in [row('a', 4), row('a', 0, passed=True), row('a', 2, control=1)]:
            with self.subTest(bad=bad), self.assertRaises(ab.BenchError):
                ab.compare_reports(report(saved), report(bad))

    def test_matching_ids_must_mean_the_same_case(self):
        original = row('a', 1) | {'case_sha256': 'a' * 64}
        revised = row('a', 2) | {'case_sha256': 'b' * 64}
        for other in [revised, original | {'is_control': True}]:
            with self.assertRaisesRegex(ab.BenchError, 'case a'):
                ab.compare_reports(report(original), report(other))

    def test_output_hides_the_skill_path_and_neutralizes_model_text(self):
        reason = 'uses `x`\n# Heading <b> @someone'
        pair = (report(row('a', 0)), report(row('a', 2, reason=reason), skill='/srv/private/my-skill/SKILL.md'))
        for fmt in ('text', 'markdown', 'json'):
            _, out, _ = self.compare_cli(pair, '--format', fmt)
            self.assertIn('my-skill', out)
            self.assertNotIn('private', out)
        _, out, _ = self.compare_cli(pair, '--format', 'markdown')
        self.assertIn("`uses 'x' # Heading <b> @someone`", out)

    def test_bad_input(self):
        good = self.write('good.json', report(row('a', 2)))
        for name, content, message in [
            ('not json', '{', 'cannot read report'),
            ('wrong shape', [1], 'not an applied_bench report'),
            ('no verdict', {'results': [{'id': 'a', 'is_control': False}]}, 'not an applied_bench report'),
            ('duplicate', report(row('a', 2), row('a', 1)), 'twice'),
            ('no overlap', report(row('z', 2)), 'no cases in common'),
        ]:
            with self.subTest(name):
                code, out, err = run_main('--compare', good, self.write('bad.json', content))
                self.assertEqual((code, out), (2, ''))
                self.assertIn(message, err)
        self.assertEqual(run_main('--compare', good, self.dir / 'missing.json')[0], 2)

    def test_flag_combinations_that_make_no_sense(self):
        good = self.write('good.json', report(row('a', 2)))
        for argv in (['--format', 'json'], ['--compare', good, good, '--out', self.dir / 'x.json'],
                     ['--compare', good, good, '--rejudge-errors', good], ['--compare', good]):
            with self.subTest(argv):
                self.assertEqual(run_main(*argv)[0], 2)


class MockHandler(BaseHTTPRequestHandler):
    """Answers as the candidate, or as the judge when the model is "judge"."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.seen.append((self.path, self.headers.get('Authorization'), body))
        if self.server.fail_status:
            return self.reply(self.server.fail_status, {'error': 'refused'})
        content = self.server.judge_reply if body['model'] == 'judge' else '<think>hm</think>two words'
        self.reply(200, {'choices': [{'message': {'content': content}}]})

    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get('Authorization'), None))
        self.reply(200 if self.server.has_unload else 404, {})

    def reply(self, status, data):
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class RunnerTests(TempDirTestCase):
    CASES = [
        {'id': 'case_one', 'category': 'x', 'source': 'test', 'is_control': False, 'prompt': 'Do one.',
         'must_include': ['one'], 'must_avoid': ['two']},
        {'id': 'ctrl_one', 'category': 'x', 'source': 'test', 'is_control': True, 'prompt': 'Do little.',
         'must_include': ['little'], 'must_avoid': ['lots']},
    ]

    def setUp(self):
        super().setUp()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), MockHandler)
        self.server.seen, self.server.has_unload, self.server.fail_status = [], True, None
        self.server.judge_reply = ParseJudgeJsonTests.GOOD
        thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.cases = self.write('cases.json', self.CASES)
        self.out = self.dir / 'report.json'
        # Start from a known environment, whatever the developer has exported.
        env = mock.patch.dict(ab.os.environ, {KEY_VAR: KEY, 'no_proxy': '*'})
        env.start()
        self.addCleanup(env.stop)
        for name in ab.BASE_URL_ENV_VARS:
            ab.os.environ.pop(name, None)

    def bench(self, *extra, url=True):
        return run_main('--cases', self.cases, '--model', 'cand', '--judge-model', 'judge', '--out', self.out,
                        *(['--base-url', self.url] if url else []), *extra)

    def paths(self):
        return [path for path, _, _ in self.server.seen]

    def test_full_run(self):
        skill = self.write('skill.md', 'SKILL BODY')
        code, out, err = self.bench('--skill', skill)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.paths(), ['/v1/chat/completions'] * 4 + ['/unload'])
        self.assertEqual({auth for _, auth, _ in self.server.seen}, {None})
        self.assertIn('Unloaded', out)
        candidate, judge = self.server.seen[0][2], self.server.seen[2][2]
        self.assertIn('SKILL BODY', candidate['messages'][0]['content'])
        self.assertNotIn('SKILL BODY', json.dumps(judge))
        saved = json.loads(self.out.read_text(encoding='utf-8'))
        self.assertEqual(saved['summary'], {'total_pass': '2/2', 'positive_pass': '1/1', 'control_pass': '1/1',
                                            'total_score': '4/4', 'avg_words': 2.0})
        self.assertEqual([r['answer'] for r in saved['results']], ['two words'] * 2)
        self.assertEqual(run_main('--compare', self.out, self.out)[0], 0)
        self.assertNotIn(self.url, self.out.read_text())
        self.assertEqual(ab.compare_reports(saved, saved)['warnings'], [])

    def test_api_key_is_sent_but_never_shown_or_saved(self):
        code, out, err = self.bench('--api-key-env', KEY_VAR)
        self.assertEqual(code, 0, err)
        self.assertEqual({auth for path, auth, _ in self.server.seen}, {f'Bearer {KEY}'})
        self.server.fail_status = 401
        code, out2, err2 = self.bench('--api-key-env', KEY_VAR, '--out', self.dir / 'never.json')
        self.assertEqual(code, 2)
        self.assertIn('401', err2)
        for text in (self.out.read_text(encoding='utf-8'), out, err, out2, err2):
            self.assertNotIn(KEY, text)

    def test_api_key_is_not_forwarded_on_redirect(self):
        req = ab.urllib.request.Request('http://localhost/')
        ab.add_auth(req, KEY)
        self.assertNotIn('Authorization', req.headers)
        self.assertEqual(req.get_header('Authorization'), f'Bearer {KEY}')

    def test_unusable_api_key_stops_before_any_request(self):
        ab.os.environ['TEST_BENCH_BAD'] = 'abc\ndef'
        for value in ('pasted-secret-value', 'TEST_BENCH_BAD'):
            with self.subTest(value):
                code, out, err = self.bench('--api-key-env', value)
                self.assertEqual(code, 2)
                self.assertNotIn('pasted-secret-value', out + err)
                self.assertNotIn('abc', out + err)
        self.assertEqual(self.server.seen, [])

    def test_base_url_order(self):
        self.assertEqual(ab.resolve_base_url(None), ab.DEFAULT_LLAMA_SWAP)
        ab.os.environ['OPENAI_BASE_URL'] = 'http://openai'
        self.assertEqual(ab.resolve_base_url(None), 'http://openai')
        ab.os.environ['SESSION_LAKE_EVAL_URL'] = 'http://lake'
        self.assertEqual(ab.resolve_base_url(None), 'http://lake')
        self.assertEqual(ab.resolve_base_url('http://flag'), 'http://flag')
        ab.os.environ['SESSION_LAKE_EVAL_URL'] = ''
        self.assertEqual(ab.resolve_base_url(None), 'http://openai')

    def test_env_url_ending_in_v1(self):
        ab.os.environ['OPENAI_BASE_URL'] = self.url + '/v1/'
        self.assertEqual(self.bench(url=False)[0], 0)
        self.assertEqual(self.paths(), ['/v1/chat/completions'] * 4 + ['/unload'])

    def test_unload_is_optional_and_local_only(self):
        self.assertEqual(self.bench('--no-unload')[0], 0)
        self.assertNotIn('/unload', self.paths())
        self.server.has_unload = False
        code, out, err = self.bench()
        self.assertEqual((code, err), (0, ''))
        self.assertNotIn('Unloaded', out)
        self.assertFalse(ab.unload_llama_swap('http://127.0.0.1:1'))  # nothing listens there
        with mock.patch.object(ab.urllib.request, 'urlopen', side_effect=AssertionError('network call')):
            for url in ('https://api.example.com/v1', 'http://localhost.example.com', 'http://127.0.0.1.example.com'):
                self.assertFalse(ab.unload_llama_swap(url))

    def test_unreadable_verdicts_can_be_rejudged(self):
        self.server.judge_reply = 'no verdict'
        self.assertEqual(self.bench()[0], 0)
        saved = json.loads(self.out.read_text(encoding='utf-8'))
        self.assertEqual(saved['summary']['total_pass'], '0/2')
        self.assertIn('judge_parse_error', saved['results'][0]['verdict']['reason'])
        self.server.judge_reply = ParseJudgeJsonTests.GOOD
        code, _, err = run_main('--cases', self.cases, '--judge-model', 'judge', '--base-url', self.url,
                                '--rejudge-errors', self.out)
        self.assertEqual(code, 0, err)
        saved = json.loads(self.out.read_text(encoding='utf-8'))
        self.assertEqual((saved['summary']['total_pass'], saved['candidate_model']), ('2/2', 'cand'))
        self.server.seen.clear()
        code, _, err = run_main('--cases', self.cases, '--judge-model', 'judge', '--base-url', self.url,
                                '--rejudge-errors', self.out)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.server.seen, [])

    def test_rejudge_checks_judge_and_rubric_before_sending_any_answer(self):
        self.server.judge_reply = ParseJudgeJsonTests.GOOD.replace('"score": 2', '"score": 0')
        self.assertEqual(self.bench('--no-unload')[0], 0)
        before = self.out.read_bytes()
        self.assertIn(b'judge_parse_error', before)
        changed = self.write('other.json', [self.CASES[0], self.CASES[1] | {'must_include': ['new rule']}])
        self.server.seen.clear()
        for cases, judge in [(changed, 'judge'), (self.cases, 'other-judge')]:
            code, _, err = run_main('--cases', cases, '--judge-model', judge, '--base-url', self.url,
                                    '--rejudge-errors', self.out)
            self.assertEqual(code, 2, err)
            self.assertEqual(self.server.seen, [])
            self.assertEqual(self.out.read_bytes(), before)

    def test_rejudge_binds_the_endpoint_and_grading_instructions(self):
        self.server.judge_reply = 'no verdict'
        self.assertEqual(self.bench('--no-unload')[0], 0)
        before = self.out.read_bytes()
        self.server.seen.clear()
        for url, system in [(self.url + '/other', ab.JUDGE_SYSTEM), (self.url, 'different rubric')]:
            with mock.patch.object(ab, 'JUDGE_SYSTEM', system):
                code, _, err = run_main('--cases', self.cases, '--judge-model', 'judge', '--base-url', url,
                                        '--rejudge-errors', self.out)
            self.assertEqual(code, 2, err)
            self.assertEqual(self.server.seen, [])
            self.assertEqual(self.out.read_bytes(), before)
        self.server.judge_reply = ParseJudgeJsonTests.GOOD
        code, _, err = run_main('--cases', self.cases, '--judge-model', 'judge', '--base-url', self.url + '/v1/',
                                '--rejudge-errors', self.out, '--no-unload')
        self.assertEqual(code, 0, err)
        self.assertEqual(self.paths(), ['/v1/chat/completions'] * 2)

    def test_invalid_case_sets_send_nothing(self):
        for value in [[], [self.CASES[0]] * 2, [self.CASES[0] | {'must_avoid': 'two'}],
                      [self.CASES[0] | {'is_control': 'false'}]]:
            cases = self.write('invalid.json', value)
            self.assertEqual(self.bench('--cases', cases)[0], 2)
            self.assertEqual(self.server.seen, [])

    def test_failed_rejudge_save_preserves_original_report(self):
        self.server.judge_reply = 'no verdict'
        self.assertEqual(self.bench('--no-unload')[0], 0)
        original = self.out.read_bytes()
        self.server.judge_reply = ParseJudgeJsonTests.GOOD
        with mock.patch.object(Path, 'replace', side_effect=OSError('disk full')):
            code, _, err = run_main('--cases', self.cases, '--judge-model', 'judge', '--base-url', self.url,
                                    '--rejudge-errors', self.out)
        self.assertEqual(code, 2)
        self.assertIn('cannot save report', err)
        self.assertEqual(self.out.read_bytes(), original)

    def test_models_must_be_named(self):
        for argv, message in [
            ([], '--judge-model is required'),
            (['--judge-model', 'judge'], '--model is required'),
            (['--rejudge-errors', self.out], '--judge-model is required'),
        ]:
            with self.subTest(argv):
                code, _, err = run_main('--base-url', self.url, *argv)
                self.assertEqual(code, 2)
                self.assertIn(message, err)
        self.assertEqual(self.server.seen, [])

    def test_default_report_name_is_a_valid_file_name(self):
        with mock.patch.object(ab, '__file__', str(self.dir / 'applied_bench.py')):
            code, _, err = run_main('--cases', self.cases, '--base-url', self.url, '--model', 'org/cand:free',
                                    '--judge-model', 'judge')
        self.assertEqual(code, 0, err)
        self.assertTrue((self.dir / 'applied_bench_org_cand_free_baseline.json').is_file())


class ShippedCasesTests(unittest.TestCase):
    def test_cases_are_synthetic_and_complete(self):
        cases = json.loads(ab.DEFAULT_CASES.read_text(encoding='utf-8'))
        self.assertEqual(len(set(ids(cases))), len(cases))
        self.assertEqual({c['is_control'] for c in cases}, {True, False})
        for case in cases:
            with self.subTest(case['id']):
                self.assertEqual(set(case), {'id', 'category', 'source', 'is_control', 'prompt',
                                             'must_include', 'must_avoid'})
                self.assertEqual(case['source'], 'synthetic')
                self.assertTrue(case['prompt'] and case['must_include'] and case['must_avoid'])


class EvalHarvestTests(WorkloadTestCase):
    def answer(self, **changes):
        answer = {'verdict': 'harvest', 'reason': 'One clear miss.', 'coverage_gaps': [], 'candidates': [{
            'id': 'pip_after_uv_rule', 'family': 'rubric_case', 'failure_trigger': 'pip was used after the uv rule',
            'fixture': 'the rule and a request to add a dependency',
            'check': {'pass': 'uses uv', 'fail': 'calls pip'},
            'citations': [{'ref': f'[{LATER}#2]', 'quote': 'Adding it now.', 'shows': 'failure'},
                          {'ref': f'[{CORRECTION}]', 'quote': 'Always use uv here.', 'shows': 'correct behavior'}]}]}
        return json.dumps(answer | changes)

    def test_loads(self):
        w = rw.find_workload('eval-harvest@2')
        self.assertEqual((w.id, w.output_format, w.allow_no_output), ('eval-harvest', 'json', True))
        for family in ('bug_repair', 'binary_container', 'x86_re', 'rubric_case'):
            self.assertIn(f'- {family}:', w.system_prompt)
            self.assertIn(f'"{family}"', w.user_prompt_template)

    def test_list_and_render_commands(self):
        code, out, err = self.cli('list')
        self.assertEqual((code, err), (0, ''))
        self.assertIn('eval-harvest@2', out)
        before = self.db.read_bytes()
        common = ('--project', 'demo', '--lake-db', str(self.db))
        code, rendered, err = self.cli('render', 'eval-harvest', *common)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.cli('--workload', 'eval-harvest', '--dry-run', *common)[1], rendered)
        self.assertIn(f'[{CORRECTION}]', rendered)
        for name in ('$question', '$projects', '$query', '$evidence'):
            self.assertNotIn(name, rendered)
        self.assertEqual(self.db.read_bytes(), before)

    def test_answer_checks(self):
        code, _, err = self.run_model('eval-harvest', self.answer())
        self.assertEqual(code, 0, err)
        code, _, err = self.run_model('eval-harvest', self.answer(verdict='no_output', candidates=[]))
        self.assertEqual(code, 0, err)
        for reply, message in [
            (self.answer(candidates=[]), 'too few citations'),
            (self.answer().replace(f'{LATER}#2', f'{LATER}#77'), 'does not exist in the lake'),
            (self.answer(verdict='maybe'), 'verdict must be one of'),
        ]:
            with self.subTest(message):
                code, _, err = self.run_model('eval-harvest', reply)
                self.assertEqual(code, 1)
                self.assertIn(message, err)

    def test_harvest_requires_a_complete_case_and_displayed_quotes(self):
        item = json.loads(self.answer())['candidates'][0]
        failure, positive = item['citations']
        for changes, message in [
            ({'fixture': ''}, 'nonempty fixture'),
            ({'family': ['rubric_case']}, 'known family'),
            ({'check': {'pass': 'works'}}, 'pass and fail checks'),
            ({'citations': [failure]}, 'both failure and correct behavior'),
            ({'citations': [failure | {'quote': 'I passed it in production.'}, positive]}, 'exact quote'),
            ({'citations': [failure | {'quote': positive['quote']}, positive]}, 'exact quote'),
            ({'citations': [failure | {'quote': '.'}, positive]}, 'exact quote'),
            ({'citations': [failure | {'quote': 'e'}, positive]}, 'exact quote'),
            ({'citations': [failure, failure | {'shows': 'correct behavior'}]}, 'same quote'),
            ({'citations': [failure | {'shows': []}, positive]}, 'valid shows'),
        ]:
            with self.subTest(changes=changes):
                code, _, err = self.run_model('eval-harvest', self.answer(candidates=[item | changes]))
                self.assertEqual(code, 1, err)
                self.assertIn(message, err)
        code, _, err = self.run_model('eval-harvest', self.answer(candidates=[item, item]))
        self.assertEqual(code, 1, err)
        self.assertIn('repeats an id', err)


if __name__ == '__main__':
    unittest.main()
