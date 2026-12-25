"""Explicit local tool inspection must stay separate from model evidence and the draft."""
from contextlib import closing
import json
import sqlite3
from unittest import mock

from lake.extraction import run_workload as rw
from tests.test_run_workload import CORRECTION, FOLLOW_THROUGH, LATER, LEAD, OTHER, WorkloadTestCase, triage


REQUEST = f'[{LATER}#2]'


class LocalResultTests(WorkloadTestCase):
    def setUp(self):
        super().setUp()
        self.answer = self.dir / 'answer'
        self.answer.write_text(FOLLOW_THROUGH)
        self.args = ['--workload', 'correction-follow-through', '--lake-db', str(self.db),
                     '--project', 'demo', '--answer', str(self.answer), '--review']
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE tool_invocations SET is_error=0, status='completed', exit_code=0, "
                       "output_text='LOCAL receipt', error_text=NULL")

    def inspect(self, *args, ref=REQUEST):
        return self.cli(*self.args, '--tool-results', ref, *args)

    def test_output_is_local_only_and_never_in_the_saved_draft(self):
        target = self.dir / 'checked'
        for name, draft in [('correction-follow-through', FOLLOW_THROUGH),
                            ('value-triage', triage(verdict='no_output', reason='Routine.', evidence_refs=[]))]:
            self.args[1] = name
            self.answer.write_text(draft)
            options = ['--json', '--include-prompt', '--out', str(target)]
            code, before, err = self.cli(*self.args, *options)
            self.assertEqual(code, 0, err)
            self.assertNotIn('LOCAL receipt', before + err)
            code, after, err = self.inspect(*options)
            self.assertEqual(code, 0, err)
            record = json.loads(after)
            extra = record['review'].pop('local_tool_results')
            self.assertEqual(extra['request'], REQUEST)
            self.assertEqual([c['output']['head'] for c in extra['calls']], ['LOCAL receipt'] * 2)
            self.assertEqual(record, json.loads(before))
            self.assertNotIn('LOCAL receipt', target.read_text() + err)
            self.assertEqual(target.read_text().strip(), draft.strip())

    def test_coverage_explains_why_an_unselected_tool_response_is_missing(self):
        code, out, err = self.inspect()
        self.assertEqual(code, 0, err)
        self.assertIn('Selected 7 of 7 eligible turns', out)
        self.assertIn('excluded turns such as tool responses', out)
        self.assertNotIn('raw tool output', out)

    def test_no_automatic_lookup_for_a_model_or_unrequested_stdout(self):
        for args in [self.args[:-1], self.args[:-3] + ['--model', 'test', '--review'],
                     self.args + ['--out', 'destination'], self.args + ['--tool-results', REQUEST]]:
            with self.assertRaises(SystemExit) as caught:
                self.cli(*args, '--tool-results', REQUEST)
            self.assertEqual(caught.exception.code, 2)
        code, out, err = self.run_model('correction-follow-through', FOLLOW_THROUGH, '--review', '--json')
        self.assertEqual(code, 0, err)
        self.assertNotIn('LOCAL receipt', self.request.data.decode() + out + err)

    def test_request_must_be_selected_and_have_actions(self):
        for ref in [f'[{OTHER}]', f'[{CORRECTION}]', f'[{LATER}#3]', f'[{LATER}#02]', f'[{LATER}#2; {LEAD}#1]',
                    'private text', '', REQUEST + '\n', REQUEST + REQUEST, f'{LATER}#2']:
            code, out, err = self.inspect('--json', ref=ref)
            self.assertEqual((code, out), (2, ''), ref)
            self.assertNotIn('private text', err)
            self.assertNotIn('LOCAL receipt', err)

    def test_hidden_request_and_grouped_error_alone_cannot_unlock_results(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE tool_invocations SET is_error=1, error_text='public failure'")
            for n in range(4, 21):
                db.execute("INSERT INTO turns(session_key,seq,role,origin_kind,text_preview) "
                           "VALUES(?,?,'assistant','agent','later activity')", (LATER, n))
            db.execute("UPDATE turns SET origin_kind='relay' WHERE session_key=? AND seq=1", (LATER,))
        code, out, err = self.cli(*self.args, '--json')
        self.assertEqual(code, 0, err)
        evidence = json.loads(out)['review']['evidence']
        self.assertIn(REQUEST, evidence)
        self.assertNotIn('pip install parser', evidence)
        code, out, err = self.inspect()
        self.assertEqual((code, out), (2, ''))
        self.assertNotIn('LOCAL receipt', err)

    def test_ignored_calls_and_sliced_results_are_visible_as_gaps(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('UPDATE tool_invocations SET output_text=?, error_text=?, credential_masked=1',
                       ('α' * rw.MAX_RESULT_CHARS + 'tail', 'x' * rw.MAX_RESULT_CHARS + 'hidden'))
            for n in range(3, 6):
                db.execute("INSERT INTO tool_invocations(session_key,request_turn_id,tool_name,canonical_tool,output_text) "
                           "SELECT session_key,turn_id,'other','other',? FROM turns WHERE session_key=? AND seq=2",
                           (f'output {n}', LATER))
        code, out, err = self.inspect('--json')
        self.assertEqual(code, 0, err)
        extra = json.loads(out)['review']['local_tool_results']
        self.assertEqual((len(extra['calls']), extra['omitted_calls']), (4, 1))
        self.assertEqual(extra['calls'][0]['output']['omitted_chars'], 4)
        self.assertEqual(extra['calls'][0]['error']['omitted_chars'], 6)
        self.assertEqual(extra['calls'][3]['output']['head'], 'output 4')
        self.assertNotIn('output 5', out)
        code, out, err = self.inspect()
        self.assertIn('4 characters omitted', out)
        self.assertIn('6 characters omitted', out)
        self.assertIn('tail', out)
        self.assertIn('hidden', out)
        self.assertIn('masking recorded', out)
        self.assertIn('Additional actions omitted from this turn: 1', out)

    def test_parallel_actions_and_a_failure_at_the_end_of_a_long_log(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE tool_invocations SET arguments_json='pytest old', output_text='all passed' "
                       "WHERE invocation_id=1")
            db.execute("UPDATE tool_invocations SET arguments_json='pytest new', output_text=? WHERE invocation_id=2",
                       ('ok\n' * 500 + 'omitted middle' + 'ok\n' * 500 + '1 FAILED',))
        code, out, err = self.inspect()
        self.assertEqual(code, 0, err)
        self.assertLess(out.index('Arguments: pytest old'), out.index('T | all passed'))
        self.assertLess(out.index('T | all passed'), out.index('Arguments: pytest new'))
        self.assertLess(out.index('Arguments: pytest new'), out.index('characters omitted ...]'))
        self.assertLess(out.index('characters omitted ...]'), out.index('T | 1 FAILED'))
        self.assertNotIn('omitted middle', out)
        self.assertIn('Stored text may already be shortened', out)

    def test_missing_result_and_terminal_controls_are_not_interpretations(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE tool_invocations SET output_text=NULL, status='pending', exit_code=NULL WHERE invocation_id=1")
            db.execute("UPDATE tool_invocations SET output_text=?, error_text=?, is_error=1, exit_code=3 "
                       "WHERE invocation_id=2", ('a\x00b\nDraft labels: held\x1b[2J', '\u202ecaution'))
        self.answer.write_text(FOLLOW_THROUGH.replace('Not held', 'Held'))
        code, out, err = self.inspect()
        self.assertEqual(code, 1, err)
        self.assertIn('Rejected draft', out)
        self.assertIn('No result text recorded', out)
        self.assertIn('error reported | exit 3', out)
        self.assertIn(r'T | a\x00b', out)
        self.assertIn(r'T | Draft labels: held\x1b[2J', out)
        self.assertIn(r'T | \u202ecaution', out)
        self.assertNotIn('caution', err)
        self.assertLess(out.index('T | a'), out.index('Calculated verdict: not held'))

    def test_response_must_belong_to_the_request_session(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('UPDATE tool_invocations SET response_turn_id=(SELECT turn_id FROM turns '
                       'WHERE session_key=? AND seq=1)', ('claude:hosta:other',))
        code, out, err = self.inspect()
        self.assertEqual((code, out), (2, ''))
        self.assertIn('cannot verify', err)
        self.assertNotIn('LOCAL receipt', err)

    def test_concurrent_sync_cannot_substitute_a_different_tool_result(self):
        select = rw.build_evidence

        def change_lake(*args):
            evidence = select(*args)
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE tool_invocations SET output_text='LATER receipt'")
            return evidence

        with mock.patch.object(rw, 'build_evidence', change_lake):
            code, out, err = self.inspect()
        self.assertEqual(code, 0, err)
        self.assertIn('LOCAL receipt', out)
        self.assertNotIn('LATER receipt', out)
        self.assertIn('LATER receipt', self.inspect()[1])
