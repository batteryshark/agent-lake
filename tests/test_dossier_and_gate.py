#!/usr/bin/env python3
"""Unit tests for build_dossier.py and check_extraction.py.

Builds an isolated synthetic session-lake.sqlite matching schema.sql, runs
build_dossier.py on it, and proves check_extraction.py catches:
  (a) bogus citation
  (b) misquoted text
  (c) relay/automation quote falsely credited as human
  (d) word-budget overrun (total & 400-word Project Note cap)
  (e) arithmetic mismatch against manifest.json
  (f) passes cleanly on a valid grounded Extraction Spec v2.1 sample
"""
from __future__ import annotations

from contextlib import chdir, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest

from lake.extraction import build_dossier, check_extraction, extract_project
from lake.paths import SCHEMA_SQL_PATH


def create_synthetic_lake(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    con.executescript(SCHEMA_SQL_PATH.read_text(encoding='utf-8'))

    # Insert 2 sessions for project 'demo'
    con.execute(
        """
        INSERT INTO sessions (
            session_key, harness, host, native_id, project_name, title, model,
            started_at, ended_at, started_ms, ended_ms, duration_ms,
            turn_count, human_message_count, relay_message_count, automation_message_count,
            tool_call_count, input_tokens, output_tokens, cache_read_tokens,
            cache_write_tokens, reasoning_tokens, cost_usd, source_origin
        ) VALUES
        ('opencode:laptop:ses_demo1', 'opencode', 'laptop', 'ses_demo1', 'demo', 'Demo Lead', 'gpt-6.1-sol',
         '2026-11-27T20:50:00Z', '2026-11-27T21:15:00Z', 1795812600000, 1795814100000, 1500000,
         5, 1, 1, 1, 1, 1000000, 100000, 2000000, 0, 50000, 0.0, 'test'),
        ('claude:builder:ses_demo2', 'claude', 'builder', 'ses_demo2', 'demo', 'Demo Worker', 'claude-opus-5-5',
         '2026-11-28T10:00:00Z', '2026-11-28T10:10:00Z', 1795860000000, 1795860600000, 600000,
         2, 1, 0, 0, 1, 500000, 100000, 1000000, 200000, 40000, 0.0, 'test')
        """
    )

    # Turns for ses_demo1:
    # #1 agent proposing slow-down context
    # #2 human: "sure yeah slow the demo stuff down"
    # #3 agent: "Setting daily cap to 1,500 credits per day now."
    # #4 relay: "Worker finished cleanly with zero failures."
    # #5 automation: "Individual quota reached. Stopping run."
    turns_data = [
        ('opencode:laptop:ses_demo1', 1, '2026-11-27T20:55:00Z', 1795812900000, 'assistant', 'agent', 'opencode-assistant',
         'openai/gpt-6.1-sol', 500000, 50000, 1000000, 0, 25000, 0.0,
         'Burn rate is elevated; should we throttle demo runs?'),
        ('opencode:laptop:ses_demo1', 2, '2026-11-27T20:58:00Z', 1795813080000, 'user', 'human', 'direct-user',
         None, 0, 0, 0, 0, 0, 0.0,
         'sure yeah slow the demo stuff down before we burn all credits'),
        ('opencode:laptop:ses_demo1', 3, '2026-11-27T21:00:00Z', 1795813200000, 'assistant', 'agent', 'opencode-assistant',
         'openai/gpt-6.1-sol', 500000, 50000, 1000000, 0, 25000, 0.0,
         'Setting daily cap to 1,500 credits per day and pausing workers.'),
        ('opencode:laptop:ses_demo1', 4, '2026-11-27T21:05:00Z', 1795813500000, 'user', 'relay', 'openchamber-relay',
         None, 0, 0, 0, 0, 0, 0.0,
         'Worker finished cleanly with zero failures on suite A.'),
        ('opencode:laptop:ses_demo1', 5, '2026-11-27T21:10:00Z', 1795813800000, 'user', 'automation', 'opencode-idle-error',
         None, 0, 0, 0, 0, 0, 0.0,
         'Individual quota reached. Stopping run automatically.'),
        ('claude:builder:ses_demo2', 1, '2026-11-28T10:00:00Z', 1795860000000, 'user', 'human', 'direct-user',
         None, 0, 0, 0, 0, 0, 0.0,
         'Run static verification on parser.c only.'),
        ('claude:builder:ses_demo2', 2, '2026-11-28T10:02:00Z', 1795860120000, 'assistant', 'agent', 'claude-assistant',
         'claude-opus-5-5', 500000, 100000, 1000000, 200000, 40000, 0.0,
         'Completed static verification of parser.c with 0 warnings.'),
    ]
    for td in turns_data:
        cur = con.execute(
            """
            INSERT INTO turns (
                session_key, seq, timestamp, timestamp_ms, role, origin_kind, origin_detail,
                model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                reasoning_tokens, cost_usd, text_preview
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            td,
        )
        tid = cur.lastrowid
        con.execute(
            """
            INSERT INTO blocks (session_key, turn_id, ordinal, kind, text)
            VALUES (?, ?, 0, 'text', ?)
            """,
            (td[0], tid, td[14]),
        )

    # Tool invocations (one error, one ok)
    t3_id = con.execute("SELECT turn_id FROM turns WHERE session_key='opencode:laptop:ses_demo1' AND seq=3").fetchone()[0]
    t7_id = con.execute("SELECT turn_id FROM turns WHERE session_key='claude:builder:ses_demo2' AND seq=2").fetchone()[0]
    con.execute(
        """
        INSERT INTO tool_invocations (
            session_key, call_id, tool_name, canonical_tool, request_turn_id,
            duration_ms, arguments_json, output_text, status, is_error, exit_code, error_text
        ) VALUES
        ('opencode:laptop:ses_demo1', 'c1', 'Bash', 'shell', ?, 120, '{"cmd":"pytest"}', 'FAIL test_budget', 'error', 1, 1, 'AssertionError: cap not enforced'),
        ('claude:builder:ses_demo2', 'c2', 'Read', 'read_file', ?, 15, '{"path":"parser.c"}', 'int main(){}', 'completed', 0, 0, NULL)
        """,
        (t3_id, t7_id),
    )

    con.execute(
        """
        INSERT INTO harness_artifacts (
            harness, host, session_key, project_name, artifact_kind, name,
            content_text, content_sha256, byte_size, updated_at, source_origin
        ) VALUES (
            'claude', 'builder', 'claude:builder:ses_demo2', 'demo', 'memory', 'MEMORY.md',
            'Demo cap rule: 1,500 credits per day.', 'abc123', 37, '2026-11-28T10:05:00Z', 'test'
        )
        """
    )
    con.commit()
    con.close()


def valid_extraction_markdown(manifest: dict) -> str:
    # Expected list-price cost:
    # ses_demo1 (opencode, gpt-6.1-sol): in=1M*$2=$2.00, billed_out=(100k+50k)*$10=$1.50, cr=2M*$0.10=$0.20 => $3.70
    # ses_demo2 (claude, claude-opus-5-5): in=0.5M*$4=$2.00, billed_out=100k*$20=$2.00, cr=1M*$0.20=$0.20, cw=0.2M*$5=$1.00 => $5.20
    # Total = $8.90, sessions = 2
    cost_usd = manifest['costs']['list_price_usd_total']
    sess_n = manifest['sessions']['project_total']
    return f"""# Demo Extraction

## In short
Demo ran a bounded verification pipeline across 2 days. Total project sessions: {sess_n}. Total list-price cost: ${cost_usd:.2f}. The key decision was throttling burn rate via a daily cap (`S1`).

## 1. Steering events

### S1. Throttle demo burn rate
- **When:** [opencode:laptop:ses_demo1#2] 2026-11-27 20:58:00
- **User said:** "sure yeah slow the demo stuff down" [opencode:laptop:ses_demo1#2]
- **First proposed by:** the agent, "should we throttle demo runs?" at 20:55:00 [opencode:laptop:ses_demo1#1]
- **First effect:** "Setting daily cap to 1,500 credits per day and pausing workers." at 21:00:00 [opencode:laptop:ses_demo1#3]
- **Before:** Burn rate was elevated while workers ran continuously [opencode:laptop:ses_demo1#1].
- **Kind:** stop
- **After:** Daily cap was set and workers paused [opencode:laptop:ses_demo1#3].
- **Could an agent have done it:** yes, by triggering an automatic burn-rate gate.

## 2. What the user did
The user accepted a throttle once (S1), saying "sure yeah slow the demo stuff down" [opencode:laptop:ses_demo1#2], and later scoped work strictly via "Run static verification on parser.c only." [claude:builder:ses_demo2#1].
Lead version: burn rate exceeds threshold -> pause workers and ask for cap confirmation.

## 3. Retro
- Goal: verify parser behavior cleanly within budget.
- Phases: Nov 27-28, 2026.
- Outcome: parser verified cleanly (S1).
- Effort: {sess_n} sessions across 2 days; total list-price cost: ${cost_usd:.2f}.
- **Biggest spends:**

| Block | Cost | Started by | Evidence | Warning pushed past | Outcome |
| --- | --- | --- | --- | --- | --- |
| Static verification | $5.20 | User [claude:builder:ses_demo2#1] | Prior cap (S1) | None | Passed |

- **Claims against reality:** none found.

## 4. Lessons and caveats

### L1. Enforce daily credit caps in harness code
- **When:** A multi-worker run exceeds projected burn rate.
- **Do:** Persist the daily cap in harness state so restarts enforce it.
- **Instead of:** Relying on chat-only prose promises.
- **Default:** Agents drop chat caps on restart.
- **Non-obvious fact:** Chat-only caps do not survive session rotation.
- **Because:** Observed in S1 [opencode:laptop:ses_demo1#3].
- **Check:** Cap survives restart in harness config.
- **Scope:** project
- **Home:** systemic issue (Y1)

## 5. Skill candidates

### K1. Static parser verification pass
- **When to use:** After a burn-rate stop (S1).
- **Inputs:** `parser.c`
- **Steps:** Run static check only without spawning workers.
- **Tools:** `Read`
- **Verify:** Zero warnings reported.
- **Pitfalls:** Widening scope back to full suite.
- **Occurrences:** S1.
- **Test scenario:** Run static check on `parser.c` under a strict token cap.

## 6. Systemic issues

### Y1. Chat-only caps are not enforced across restarts
- **Pattern:** Daily cap stated in prose without harness enforcement.
- **Occurrences:** S1 [opencode:laptop:ses_demo1#3].
- **Cost:** $3.70 before pause.
- **Status:** open
- **Fix:** Store cap in runtime config.
- **Rule:** none

## 7. Project note
Demo is a small verification harness for `parser.c`, currently clean.
Code lives in `parser.c`; verify by running static analysis (`K1`).
Key decision: throttle worker fan-out with a 1,500-credit cap (`S1`).
Open threads: none.
Dead ends: none.

## 8. Benchmark cases

### B1. Static check of parser.c
- **Task:** Verify `parser.c` statically without spawning workers.
- **Inputs:** `/demo/parser.c`
- **Check:** Output reports 0 warnings.
- **Result:** `claude-opus-5-5` passed in [claude:builder:ses_demo2#2].
"""


def run_tests() -> None:
    with tempfile.TemporaryDirectory(prefix='dossier_test_') as td:
        tmp = Path(td)
        db_path = tmp / 'session-lake.sqlite'
        dossier_dir = tmp / 'dossier-demo'
        create_synthetic_lake(db_path)

        # 1. Build dossier on synthetic DB
        manifest = build_dossier.build_dossier(
            slug='demo',
            projects=['demo'],
            include_chief_query=None,
            chief_projects=[],
            out_dir=dossier_dir,
            lake_db=db_path,
            fts_db=None,
        )
        assert manifest['sessions']['project_total'] == 2, manifest
        assert abs(manifest['costs']['list_price_usd_total'] - 8.90) < 0.01, manifest['costs']
        for fname in manifest['files']:
            assert (dossier_dir / fname).exists(), f'missing {fname}'

        manifest_path = dossier_dir / 'manifest.json'
        base_md = valid_extraction_markdown(manifest)

        # (f) Valid grounded sample MUST PASS
        p_ok = tmp / 'ok.md'
        p_ok.write_text(base_md, encoding='utf-8')
        rep_ok = check_extraction.verify_extraction(p_ok, db_path, manifest_path=manifest_path)
        assert rep_ok['ok'], f'Expected PASS on valid sample, got: {rep_ok["problems"]}'
        assert rep_ok['citations_checked'] >= 6
        assert rep_ok['quotes_checked'] >= 4
        assert rep_ok['arithmetic_checked'] >= 2
        print('  [PASS] (valid sample) clean pass verified')

        # (a) Bogus citation MUST FAIL
        p_bogus = tmp / 'bogus.md'
        p_bogus.write_text(base_md.replace('[claude:builder:ses_demo2#2]', '[claude:builder:ses_NONEXISTENT#999]'), encoding='utf-8')
        rep_a = check_extraction.verify_extraction(p_bogus, db_path, manifest_path=manifest_path)
        codes_a = {p['code'] for p in rep_a['problems']}
        assert not rep_a['ok'] and 'bogus_citation' in codes_a, rep_a['problems']
        print('  [PASS] (a) bogus citation caught:', [p['message'] for p in rep_a['problems'] if p['code'] == 'bogus_citation'][0])

        # (b) Misquoted text MUST FAIL
        p_misq = tmp / 'misquote.md'
        p_misq.write_text(base_md.replace('sure yeah slow the demo stuff down', 'immediately delete the entire repository'), encoding='utf-8')
        rep_b = check_extraction.verify_extraction(p_misq, db_path, manifest_path=manifest_path)
        codes_b = {p['code'] for p in rep_b['problems']}
        assert not rep_b['ok'] and 'misquoted_text' in codes_b, rep_b['problems']
        print('  [PASS] (b) misquoted text caught:', [p['message'] for p in rep_b['problems'] if p['code'] == 'misquoted_text'][0])

        # (c) Relay / automation quote falsely credited as human MUST FAIL
        # Replace User said quote with the verbatim RELAY turn (#4) and What the user did with AUTOMATION turn (#5)
        bad_attr = base_md.replace(
            '- **User said:** "sure yeah slow the demo stuff down" [opencode:laptop:ses_demo1#2]',
            '- **User said:** "Worker finished cleanly with zero failures on suite A." [opencode:laptop:ses_demo1#4]',
        ).replace(
            '"Run static verification on parser.c only." [claude:builder:ses_demo2#1]',
            '"Individual quota reached. Stopping run automatically." [opencode:laptop:ses_demo1#5]',
        )
        p_attr = tmp / 'bad_attr.md'
        p_attr.write_text(bad_attr, encoding='utf-8')
        rep_c = check_extraction.verify_extraction(p_attr, db_path, manifest_path=manifest_path)
        attr_fails = [p for p in rep_c['problems'] if p['code'] == 'human_attribution']
        assert not rep_c['ok'] and len(attr_fails) >= 2, rep_c['problems']
        print(f'  [PASS] (c) relay & automation misattribution caught ({len(attr_fails)} violations)')

        # (d) Word-budget overrun (400-word Project Note cap & total word cap) MUST FAIL
        filler_450 = ' '.join(f'word{i}' for i in range(450))
        p_over = tmp / 'over_budget.md'
        p_over.write_text(base_md.replace('Dead ends: none.', f'Dead ends: none. {filler_450}'), encoding='utf-8')
        rep_d = check_extraction.verify_extraction(p_over, db_path, manifest_path=manifest_path)
        codes_d = {p['code'] for p in rep_d['problems']}
        assert not rep_d['ok'] and 'section_budget' in codes_d, rep_d['problems']
        print('  [PASS] (d) Project Note >400 word budget overrun caught')

        filler_3200 = ' '.join(f'extra{i}' for i in range(3200))
        p_over_tot = tmp / 'over_total.md'
        p_over_tot.write_text(base_md + f'\n{filler_3200}\n', encoding='utf-8')
        rep_d2 = check_extraction.verify_extraction(p_over_tot, db_path, manifest_path=manifest_path)
        codes_d2 = {p['code'] for p in rep_d2['problems']}
        assert not rep_d2['ok'] and 'word_budget' in codes_d2, rep_d2['problems']
        print('  [PASS] (d2) total >3000 word budget overrun caught')

        # (e) Arithmetic mismatch against manifest.json MUST FAIL
        p_arith = tmp / 'bad_arith.md'
        p_arith.write_text(
            base_md.replace(f'Total list-price cost: ${manifest["costs"]["list_price_usd_total"]:.2f}', 'Total list-price cost: $999.00'),
            encoding='utf-8',
        )
        rep_e = check_extraction.verify_extraction(p_arith, db_path, manifest_path=manifest_path)
        codes_e = {p['code'] for p in rep_e['problems']}
        assert not rep_e['ok'] and 'arithmetic_mismatch' in codes_e, rep_e['problems']
        print('  [PASS] (e) arithmetic mismatch against manifest.json caught')

    print('ALL UNIT TESTS PASSED!')


class DossierTest(unittest.TestCase):
    def test_batch_commands_use_caller_paths_outside_checkout(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            lake = Path('sample lake.sqlite')
            create_synthetic_lake(lake)
            spec = {'name': 'demo', 'projects': ['demo']}
            folder = Path('my dossier')
            manifest = extract_project.run_build_dossier(spec, folder, lake, Path('missing.sqlite'))
            draft = Path('draft.md')
            draft.write_text(valid_extraction_markdown(manifest), encoding='utf-8')
            report = extract_project.run_check_extraction(draft, folder / 'manifest.json', lake)
            self.assertTrue(report['ok'], report)

    def test_extraction_gate(self):
        with redirect_stdout(io.StringIO()):
            run_tests()

    def test_cross_project_search_requires_named_projects(self):
        args = ['--name', 'demo', '--projects', 'demo', '--include-chief-query', 'topic']
        with redirect_stderr(io.StringIO()) as message, self.assertRaises(SystemExit) as err:
            build_dossier.parse_args(args)
        self.assertEqual(err.exception.code, 2)
        self.assertIn('requires explicit --chief-projects', message.getvalue())
        self.assertEqual(build_dossier.parse_args(args + ['--chief-projects', 'team']).chief_projects, ['team'])


if __name__ == '__main__':
    run_tests()
