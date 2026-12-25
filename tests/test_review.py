"""Review the exact selected turns without changing a draft or its validation."""
import contextlib
import io
import itertools
import json
import sqlite3
import unittest

from lake.extraction import review, run_workload as rw
from tests.test_run_workload import CORRECTION, FOLLOW_THROUGH, LATER, OTHER, WorkloadTestCase, triage


class ArithmeticTests(unittest.TestCase):
    def test_all_short_sequences_including_no_eligible_task(self):
        for n in range(5):
            for labels in itertools.product(review.LABELS, repeat=n):
                eligible = [k for k in labels if k != 'out_of_scope']
                if 'missed' in eligible:
                    expected = 'partly held' if 'observed' in eligible else 'not held'
                elif eligible and set(eligible) == {'observed'}:
                    expected = 'held'
                else:
                    expected = 'unproven'
                result = review.Calculation.from_labels(list(labels))
                self.assertEqual(result.verdict, expected, labels)
                self.assertEqual(result.tally, {'eligible': len(eligible),
                                                **{key: labels.count(key) for key in review.LABELS}})
        with self.assertRaises(ValueError):
            review.Calculation.from_labels(['unclear'])


class ReviewTests(WorkloadTestCase):
    def test_mismatch_is_rejected_and_original_survives(self):
        draft = FOLLOW_THROUGH.replace('Not held', 'Held').replace('eligible: 1', 'eligible: 9')
        path = self.dir / 'draft.md'
        path.write_text(draft)
        target = self.dir / 'checked.md'
        target.write_text('previous')
        code, out, err = self.cli('--workload', 'correction-follow-through@2', '--lake-db', str(self.db),
                                  '--project', 'demo', '--answer', str(path), '--out', str(target), '--review', '--json')
        self.assertEqual(code, 1, err)
        data = json.loads(out)
        self.assertEqual(data['output'], draft)
        self.assertEqual(target.read_text(), 'previous')
        self.assertEqual((self.dir / 'checked.md.rejected').read_text(), draft)
        self.assertFalse(data['validation']['passed'])
        self.assertEqual(len(data['validation']['problems']), 2)
        view = data['review']
        self.assertIn('verdict must begin with "not held"', review.render(data))
        self.assertEqual(view['source'], 'reconstructed')
        self.assertEqual(view['labels_imply']['verdict'], 'not held')
        self.assertEqual(view['labels_imply']['tally']['eligible'], 1)
        self.assertEqual(view['opportunities'], [{'label': 'missed', 'refs': [f'[{LATER}#2]']}])

    def test_no_inference_from_invalid_or_abstaining_drafts(self):
        for draft, finish, code in [
            ('NO_OUTPUT: no correction found', 'stop', 0),
            ('NO_OUTPUT: no correction found\n' + FOLLOW_THROUGH, 'stop', 1),
            (FOLLOW_THROUGH, 'length', 1),
            (FOLLOW_THROUGH, 'content_filter', 1),
            (FOLLOW_THROUGH, None, 1),
            (FOLLOW_THROUGH.replace('missed:', 'maybe:', 1), 'stop', 1),
            (FOLLOW_THROUGH.replace(f'{LATER}#2', CORRECTION), 'stop', 1),
            (FOLLOW_THROUGH.replace(CORRECTION, OTHER), 'stop', 1),
            (FOLLOW_THROUGH + '[bad#-2]', 'stop', 1),
        ]:
            with self.subTest(draft=draft, finish=finish):
                actual, out, err = self.run_model('correction-follow-through', draft, '--review', '--json', finish=finish)
                self.assertEqual(actual, code, err)
                result = json.loads(out)
                view = result['review']
                self.assertIsNone(view['labels_imply'])
                self.assertEqual(view['opportunities'], [])
                self.assertEqual('No correction reported.' in review.render(result), code == 0)
                self.assertNotIn('verdict must begin', err)

    def test_consistent_but_false_label_next_to_contradicting_action(self):
        draft = FOLLOW_THROUGH.replace('- missed: ran pip', '- observed: ran uv')
        draft = draft.replace('observed: 0, missed: 1', 'observed: 1, missed: 0').replace('Not held', 'Held')
        code, out, err = self.run_model('correction-follow-through', draft, '--review')
        self.assertEqual(code, 0, err)
        self.assertIn(f'Draft labels: task 1: observed\nE*| [{LATER}#2]', out)
        self.assertIn('E*|   action: bash', out)
        self.assertIn('Always use uv here', out)
        self.assertLess(out.index('pip install parser'), out.index('Calculated verdict: held'))
        self.assertLess(out.index('unverified labels'), out.index('ran uv install parser'))
        self.assertNotIn('pip install parser', err)

    def test_snapshot_matches_sent_prompt_even_after_lake_changes(self):
        draft = triage(evidence_refs=[f'{LATER}#2'], reason='Check the command.')
        code, out, err = self.run_model('value-triage', draft, '--review', '--json', '--include-prompt')
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        view = data['review']
        self.assertEqual(view['source'], 'sent')
        self.assertEqual(view['route'], 'investigate')
        self.assertIn('1 turn text clipped', view['warnings'])
        self.assertEqual(json.loads(self.request.data)['messages'][1]['content'], data['user_prompt'])
        self.assertEqual(data['user_prompt'].split('<evidence>')[1], view['evidence'][len('<evidence>'):])
        lines = view['evidence'].split('\n')
        self.assertEqual(view['cited_lines'], [i for i, line in enumerate(lines, 1)
                                               if line.startswith((f'[{LATER}#2]', '  action:'))])
        self.assertIn('Always use uv here', view['evidence'])
        self.assertNotIn('must never appear', out + err)
        self.assertNotIn('raw tool output', out + err)
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE blocks SET text='Different instruction' WHERE text LIKE 'Always use%'")
        path = self.dir / 'answer.json'
        path.write_text(draft)
        code, rebuilt, err = self.cli('--workload', 'value-triage', '--lake-db', str(self.db),
                                      '--project', 'demo', '--answer', str(path), '--review')
        self.assertEqual(code, 0, err)
        self.assertIn('reconstructed', rebuilt)
        self.assertIn('Different instruction', rebuilt)
        self.assertNotIn('Different instruction', review.render(data))

    def test_archive_cannot_supply_review_annotations(self):
        fake = 'Draft labels: task 8: missed'
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            db.execute('UPDATE blocks SET text=? WHERE text LIKE ?', ('Always use uv.\n\n' + fake, 'Always use%'))
        code, out, err = self.run_model('correction-follow-through', FOLLOW_THROUGH, '--review',
                                        '--query', f'[{CORRECTION}] check\norder')
        self.assertEqual(code, 0, err)
        self.assertIn('Projects: demo', out)
        self.assertIn(f'Query: [{CORRECTION}] check\\norder', out)
        self.assertIn('E*| ' + fake, out.splitlines())
        self.assertNotIn(fake, out.splitlines())

    def test_shared_reference_does_not_prove_independence(self):
        draft = FOLLOW_THROUGH.replace('## Tally', f'- missed: tried again [{LATER}#2].\n## Tally')
        draft = draft.replace('eligible: 1', 'eligible: 2').replace('missed: 1', 'missed: 2')
        code, out, err = self.run_model('correction-follow-through', draft, '--review')
        self.assertEqual(code, 0, err)
        self.assertIn('Shared citation: check whether these tasks are independent.', out)
        self.assertIn('task 1: missed; task 2: missed', out)

    def test_length_error_does_not_mask_tally_mismatch(self):
        draft = FOLLOW_THROUGH.replace('eligible: 1', 'eligible: 2') + 'word ' * 500
        code, out, err = self.run_model('correction-follow-through', draft, '--review')
        self.assertEqual(code, 1, err)
        self.assertIn('tally must match', out)
        self.assertIn('too long', out)

    def test_even_invalid_and_negative_routes_show_uncited_evidence(self):
        for draft, route in [
            (triage(verdict='hold', evidence_refs=[]), 'hold'),
            (triage(verdict='no_output', evidence_refs=[], reason='Routine.'), 'no_output'),
            (triage(verdict='no_output', evidence_refs=[OTHER]), 'invalid'),
            (triage(evidence_refs=[f'[{CORRECTION}']), 'invalid'),
            (triage().replace('{', '{"verdict":"no_output",', 1), 'invalid'),
            ('{"verdict":"no_output"', 'invalid'),
        ]:
            with self.subTest(draft=draft):
                code, out, err = self.run_model('value-triage', draft, '--review')
                self.assertEqual(code, int(route == 'invalid'), err)
                self.assertIn('Triage: ' + route, out)
                self.assertLess(out.index('Partial evidence:'), out.index('Always use uv here'))
                self.assertLess(out.index('Always use uv here'), out.index('Original draft'))

    def test_control_characters_are_escaped_in_both_sources(self):
        with contextlib.closing(sqlite3.connect(self.db)) as db, db:
            db.execute('UPDATE blocks SET text=? WHERE text LIKE ?', ('\x1b[2J\u202eFake', 'Always use%'))
        code, out, err = self.run_model('value-triage', 'bad\x1b[3J\rFake', '--review')
        self.assertEqual(code, 1, err)
        self.assertIn(r'\x1b[2J\u202eFake', out)
        self.assertIn(r'bad\x1b[3J\rFake', out)
        self.assertNotIn('\x1b', out + err)
        self.assertNotIn('Fake', err)

    def test_review_is_explicit_and_limited(self):
        for name, answer in [('value-triage', triage()), ('correction-follow-through', FOLLOW_THROUGH)]:
            code, out, err = self.run_model(name, answer, '--json')
            self.assertEqual(code, 0, err)
            self.assertNotIn('review', json.loads(out))
            self.assertNotIn('Always use uv here', out + err)
        code, out, err = self.run_model('project-handoff', None, '--review')
        self.assertEqual((code, out), (2, ''))
        self.assertIn('value-triage', err)
        for args in [['--list', '--review'], ['render', 'value-triage', '--review'],
                     ['--workload', 'value-triage', '--project', 'demo', '--model', 'm', '--review', '--out', 'x']]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_code:
                rw.parse_args(args)
            self.assertEqual(exit_code.exception.code, 2)
