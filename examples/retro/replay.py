#!/usr/bin/env python3
"""Check saved retrospectives against an invented conversation. No model, network or real data.

  python3 examples/retro/replay.py            check every case and print its verdict
  python3 examples/retro/replay.py --prompt   print the prompt a model would receive
  python3 examples/retro/replay.py --lake DB  also keep the synthetic lake at DB, a new file

Exits 0 when every case gets the verdict it should, otherwise 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

HERE = Path(__file__).resolve().parent
# The example can run by absolute path from outside the checkout.
sys.path.insert(0, str(HERE.parents[1]))
from lake.extraction import run_workload as rw  # noqa: E402
from lake.paths import SCHEMA_SQL_PATH  # noqa: E402


def make_lake(path: Path) -> None:
    """Load conversation.json into a new lake."""
    con = sqlite3.connect(path)
    con.executescript(SCHEMA_SQL_PATH.read_text(encoding='utf-8'))
    for start, s in enumerate(json.loads((HERE / 'conversation.json').read_text(encoding='utf-8'))['sessions']):
        harness, host, native_id = s['key'].split(':')
        con.execute(
            'INSERT INTO sessions (session_key, harness, host, native_id, project_name, title, started_at, ended_at, '
            "started_ms, turn_count, tool_call_count, source_origin) VALUES (?,?,?,?,?,?,?,?,?,?,?,'example')",
            (s['key'], harness, host, native_id, s['project'], s['title'], s['started_at'], s['started_at'],
             start, len(s['turns']), sum('action' in t for t in s['turns'])))
        for seq, t in enumerate(s['turns'], 1):
            turn_id = con.execute(
                'INSERT INTO turns (session_key, seq, timestamp, timestamp_ms, role, origin_kind, text_preview) '
                'VALUES (?,?,?,?,?,?,?)',
                (s['key'], seq, s['started_at'], start, t['role'], t['origin'], t['text'][:80])).lastrowid
            con.execute("INSERT INTO blocks (session_key, turn_id, ordinal, kind, text) VALUES (?,?,0,'text',?)",
                        (s['key'], turn_id, t['text']))
            if 'action' in t:
                con.execute(
                    'INSERT INTO tool_invocations (session_key, tool_name, canonical_tool, request_turn_id, '
                    "arguments_json, status, is_error) VALUES (?,?,'other',?,?,'completed',0)",
                    (s['key'], t['action']['tool'], turn_id, json.dumps(t['action']['arguments'])))
    con.commit()
    con.close()


def cases(limit: int) -> list[tuple[str, str, str, str]]:
    """Return (name, project, answer, expected verdict)."""
    answers = {p.stem: p.read_text(encoding='utf-8').strip() for p in (HERE / 'answers').glob('*.md')}
    valid = answers['valid']
    padding = limit - rw.count_words(valid)
    return [
        ('valid', 'tide-report', valid, 'PASS'),
        ('at the word limit', 'tide-report', valid + ' word' * padding, 'PASS'),
        ('one word over', 'tide-report', valid + ' word' * (padding + 1), 'FAIL'),
        ('fabricated citation', 'tide-report', answers['fabricated'], 'FAIL'),
        # The checks prove that a cited turn exists and was shown, not that it says what the answer claims.
        ('false number with a real citation, which only a reader can catch', 'tide-report',
         valid.replace('saw 41 seconds', 'saw 4 seconds'), 'PASS'),
        ('empty evidence, abstains', 'empty-shell', answers['abstain'], 'PASS (no_output)'),
        ('empty evidence, answers anyway', 'empty-shell', valid, 'FAIL'),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prompt', action='store_true', help='print the prompt and stop')
    ap.add_argument('--lake', type=Path, metavar='DB', help='keep the synthetic lake at this new path')
    args = ap.parse_args()
    if args.lake and args.lake.exists():
        ap.error(f'{args.lake} already exists')

    w = rw.find_workload('retro')
    wrong = 0
    with tempfile.TemporaryDirectory() as tmp:
        db = args.lake or Path(tmp) / 'lake.sqlite'
        make_lake(db)
        con = rw.open_ro(db)
        try:
            evidence = {p: rw.build_evidence(con, w.evidence_selector, [p]) for p in ('tide-report', 'empty-shell')}
            if args.prompt:
                print('\n\n'.join(rw.render_prompt(w, ['tide-report'], '', evidence['tide-report'].text)))
                return 0
            for name, project, answer, expected in cases(w.max_words):
                check = rw.validate_output(con, w, answer, evidence[project])
                verdict = ('PASS (no_output)' if check['no_output'] else 'PASS') if check['passed'] else 'FAIL'
                wrong += verdict != expected
                print(f'{name}: {verdict}, {check["words"]} words, {check["citations"]} citations'
                      + ('' if verdict == expected else f'  <-- expected {expected}'))
                for problem in check['problems']:
                    print(f'  - {problem}')
        finally:
            con.close()
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
