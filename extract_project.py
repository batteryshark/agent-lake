#!/usr/bin/env python3
"""Local batch extraction runner (Spec v2.1) via llama-swap.

Orchestrates the end-to-end learning-pipeline extraction flow for one or more projects:
  1. Build deterministic read-only dossier via build_dossier.py
  2. Draft Spec v2.1 report with the draft model (local llama-swap)
  3. Gate deterministically with check_extraction.py (max 2 targeted repair passes)
  4. Run a blind audit with a second model family against manifest + sampled raw DB turns
  5. Promote PASS outputs to extractions/<slug>-v2.1.md or quarantine failures to
     extractions/_quarantine/<slug>/ with explicit reason codes, then unload GPU VRAM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

from paths import REPO_ROOT, default_fts_db, default_lake_db, default_llama_swap_url
from site_config import site

ROOT = REPO_ROOT
DEFAULT_LAKE_DB = default_lake_db()
DEFAULT_FTS_DB = default_fts_db()
DEFAULT_DOSSIERS_DIR = ROOT / 'dossiers'
DEFAULT_OUT_DIR = ROOT / 'extractions'
DEFAULT_LLAMA_SWAP = default_llama_swap_url()

BUILD_DOSSIER = ROOT / 'build_dossier.py'
CHECK_EXTRACTION = ROOT / 'check_extraction.py'

CITATION_RE = re.compile(r'\[([a-z0-9_-]+:[a-z0-9_.-]+:[^\]#\s`]+)#(\d+)(?::(\d+))?\]')

SPEC_V21_SYSTEM = """You are a strict evidence-grounded learning-pipeline extractor producing an Extraction Spec v2.1 Markdown report.
Use ONLY facts, numbers, verbatim quotes, and `[session_key#seq]` citations explicitly present in the provided dossier.

HARD SCHEMA & GATE RULES (deterministically verified by check_extraction.py):
1. Output ONLY the raw Markdown report (no preamble, no outer ```markdown fence).
2. Total length MUST be <= 2,850 words (hard cap 3,000 words outside fenced code blocks).
3. Include ALL 9 required top-level sections with these EXACT headings and word caps:
   - `## In short` (<= 135 words) — MUST include exact manifest figures on ONE semicolon-separated line in this exact order (using semicolons `;`, NEVER newlines or commas before `Billed`):
     `Total project sessions: <N>; Total list-price cost: $<X.XX>; Total raw tokens: <T>; Cache read tokens: <C>; Billed output tokens: <B>; Total input tokens: <I>.`
   - `## 1. Steering events` (4 to 8 items `### S1 — ...` through `### S8 — ...`; cap 10). EVERY `S` item MUST have these exact bold bullet fields:
     - **When:** YYYY-MM-DD HH:MM:SSZ `[session_key#seq]`
     - **User said:** `"exact verbatim substring from that human turn"` `[session_key#seq]`
     - **First proposed by:** `user` (or `agent`/`chief`/`lead`) HH:MM:SSZ (`"exact verbatim quote"` `[session_key#seq]`)  <-- MUST contain BOTH a `"quote"` AND a time (`HH:MM` or `HH:MM:SS`)!
     - **First effect:** YYYY-MM-DD HH:MM:SSZ ... `[session_key#seq]`  <-- Cite the first following agent/tool turn from the window's `After / First Effect` block; MUST contain a time within 10 minutes of `When`, OR explicitly include the word `delay:` explaining why it took >10 minutes!
     - **Before:** concise prior state `[session_key#seq]`
     - **Kind:** MUST begin with ONE exact allowed keyword: `method`, `oracle`, `pivot`, `priority`, `quality-bar`, `reset`, `scope`, `stop`, or `unblock` (NEVER copy dossier tags like `cap_or_throttle` or `correction_or_frustration`!).
     - **After:** concise downstream outcome `[session_key#seq]`
     - **Could an agent have done it:** Yes / No / Partly — concise reason.
   - `## 2. What the user did` (<= 400 words; EVERY quoted turn here MUST have `origin_kind = 'human'` in the dossier — NEVER cite an `agent`, `relay`, or `automation` turn for a user quote!).
   - `## 3. Retro` (<= 600 words) — MUST include BOTH exact subheadings/labels:
     - `### Biggest spends` (table matching exact manifest/03-costs-and-spends.md breakdown)
     - `### Claims against reality` (verifiable project claims checked against evidence)
   - `## 4. Lessons` (3 to 6 items `### L1 — ...`; cap 8). EVERY `L` item MUST reference at least one `S`-number (e.g. `S1`) and include ALL exact bold fields:
     - **When:** trigger situation (cite `S<n>`)
     - **Do:** (or **Watch for:**) concrete action
     - **Instead of:** anti-pattern
     - **Default:** baseline behavior
     - **Non-obvious fact:** mechanism-grounded insight
     - **Because:** evidence `[session_key#seq]` and `S<n>`
     - **Check:** concrete verification step
     - **Scope:** `project` (use `project` unless you have a verified `Second project` citation from another project in the dossier)
     - **Home:** MUST start with one of: `project note`, `lead playbook`, `skill K<n>` (naming an actual `K` item in §5), `systemic issue Y<n>` (naming an actual `Y` item in §6), or `facts lookup` (if `facts lookup`, also include **Last checked:** YYYY-MM-DD). NEVER use `caveat` unless `Scope: general`.
   - `## 5. Skill candidates` (1 to 3 items `### K1 — ...`). EVERY `K` item MUST reference at least one `S`-number (e.g. `S2`) and include ALL 8 exact bold fields:
     - **When to use:** ...
     - **Inputs:** ...
     - **Steps:** ...
     - **Tools:** ...
     - **Verify:** ...
     - **Pitfalls:** ...
     - **Occurrences:** ... (cite `S<n>` and `[session_key#seq]`)
     - **Test scenario:** ...
   - `## 6. Systemic issues` (2 to 4 items `### Y1 — ...`). EVERY `Y` item MUST reference at least one `S`-number and include ALL 6 exact bold fields:
     - **Pattern:** ...
     - **Occurrences:** ... (cite `S<n>` and `[session_key#seq]`)
     - **Cost:** ...
     - **Status:** ...
     - **Fix:** ...
     - **Rule:** ...
   - `## 7. Project note` (<= 350 words) — MUST contain a `**Dead ends:**` line summarizing dead ends/abandoned paths.
   - `## 8. Benchmark cases` (2 to 5 items `### B1 — ...`; cap 8). EVERY `B` item MUST include a `[session_key#seq]` citation and ALL 4 exact bold fields:
     - **Task:** ...
     - **Inputs:** MUST include a real commit hash (7–40 hex chars) OR a real file path containing `/` from the dossier!
     - **Check:** ...
     - **Result:** ... `[session_key#seq]`

CRITICAL GROUNDING RULES:
- EVERY `"quote"` placed on a line with `[session_key#seq]` MUST be an EXACT verbatim substring of that turn's text in the dossier. Never paraphrase inside quotes; never quote a session title as turn `#1`.
- NEVER quote a turn whose text is a delegated worker report / `[lead]` / `a2a` status update as if the human principal typed it! Pick genuine human steering turns from `05-steering-windows.md` and `01-human-timeline.md`.
- NEVER repeat the same 6+-word quote in more than 2 sections/items (outside `In short`).
- Keep `In short` concise and exact; never invent citations or numbers not in the dossier."""


BLIND_AUDIT_SYSTEM = """You are a strict, skeptical blind auditor for an engineering learning pipeline.
Audit the extraction report against:
  (A) The authoritative manifest numbers, AND
  (B) The raw ground-truth turns fetched directly from session-lake.sqlite.

Check for REAL substantive defects:
1. Human misattribution: crediting an agent, relay, automation, or delegated worker-report message as principal user speech.
2. Contradicted evidence / overclaiming: claiming a fact or outcome that the cited raw turn contradicts or qualifies as failed/superseded/unknown.
3. Arithmetic / spend fabrication: reported session counts, list-price USD totals, or token totals disagreeing with manifest.json.
4. Fabricated steering timeline: claiming a user decision or timing unsupported by the cited turns.

Do NOT reject for minor stylistic preferences or conciseness if the claims are factually grounded.
Return ONLY valid JSON:
{"verdict": "PASS" or "REJECT", "defects": ["concise defect 1", ...], "summary": "one sentence"}"""


class ServiceUnavailableError(RuntimeError):
    """Raised on shared infrastructure failures (missing DB or unreachable llama-swap)."""


def open_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise ServiceUnavailableError(f'Database not found: {db_path}')
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA query_only = ON')
    return con


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 600) -> dict[str, Any]:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method='POST' if data is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode('utf-8')
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')[:400]
        raise RuntimeError(f'llama-swap HTTP {exc.code} ({url}): {body}') from exc
    except urllib.error.URLError as exc:
        raise ServiceUnavailableError(f'llama-swap request failed ({url}): {exc}') from exc


def check_llama_swap(base_url: str) -> list[str]:
    resp = http_json(f'{base_url.rstrip("/")}/v1/models', timeout=15)
    return [m['id'] for m in resp.get('data', []) if isinstance(m, dict) and 'id' in m]


def unload_llama_swap(base_url: str) -> None:
    try:
        req = urllib.request.Request(f'{base_url.rstrip("/")}/unload', method='GET')
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception:
        pass


def chat_complete(
    base_url: str,
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 10000,
    temperature: float = 0.0,
    timeout: int = 600,
) -> dict[str, Any]:
    is_glimmer = 'glimmer' in model
    payload: dict[str, Any] = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ],
        'temperature': temperature,
        'max_tokens': max_tokens,
        'stream': False,
        'chat_template_kwargs': {'reasoning_effort': 'low'} if is_glimmer else {'enable_thinking': False},
    }
    if is_glimmer:
        payload['reasoning_effort'] = 'low'

    t0 = time.time()
    body = http_json(f'{base_url.rstrip("/")}/v1/chat/completions', payload=payload, timeout=timeout)
    elapsed = round(time.time() - t0, 2)
    choice = body['choices'][0]
    msg = choice['message']
    return {
        'content': (msg.get('content') or '').strip(),
        'reasoning': (msg.get('reasoning_content') or '').strip(),
        'finish_reason': choice.get('finish_reason'),
        'elapsed_s': elapsed,
        'usage': body.get('usage') or {},
        'timings': body.get('timings') or {},
    }


def strip_outer_fence(text: str) -> str:
    s = text.strip()
    if s.startswith('```'):
        s = re.sub(r'^```[a-zA-Z0-9_-]*\n', '', s)
        s = re.sub(r'\n```$', '', s)
    return s.strip()


def run_build_dossier(
    spec: dict[str, Any],
    dossier_dir: Path,
    lake_db: Path,
    fts_db: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable, str(BUILD_DOSSIER),
        '--name', spec['name'],
        '--projects', *spec['projects'],
        '--out-dir', str(dossier_dir),
        '--lake-db', str(lake_db),
        '--fts-db', str(fts_db),
    ]
    if spec.get('chief_query'):
        cmd.extend(['--include-chief-query', spec['chief_query'], '--chief-projects', *spec['chief_projects']])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'build_dossier.py failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:500]}')
    return json.loads((dossier_dir / 'manifest.json').read_text(encoding='utf-8'))


def run_check_extraction(
    md_path: Path,
    manifest_path: Path,
    lake_db: Path,
    phases: int = 1,
) -> dict[str, Any]:
    cmd = [
        sys.executable, str(CHECK_EXTRACTION),
        str(md_path),
        '--lake-db', str(lake_db),
        '--manifest', str(manifest_path),
        '--phases', str(phases),
        '--json',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f'check_extraction.py errored (rc={proc.returncode}): {proc.stderr[:400]}')
    return json.loads(proc.stdout)


def sample_steering_windows(raw_text: str, max_chars: int = 58000) -> str:
    """Keep header + chronologically spread subset of steering windows within budget."""
    parts = re.split(r'(?=^## Window )', raw_text, flags=re.M)
    if len(parts) <= 1 or len(raw_text) <= max_chars:
        return raw_text[:max_chars]
    header, windows = parts[0], parts[1:]
    # Prefer windows that don't look like mirrored/delegated system prompts while keeping spread
    selected: list[str] = []
    budget = max_chars - len(header)
    # Sample evenly across all windows so late-project stops/pivots are always represented
    step = max(1, len(windows) // 36)
    indices = list(range(0, len(windows), step))
    if (len(windows) - 1) not in indices:
        indices.append(len(windows) - 1)
    used = 0
    for idx in indices:
        w = windows[idx]
        if len(w) > 2600:
            w = w[:2550].rstrip() + '\n... [window truncated]\n'
        if used + len(w) > budget:
            break
        selected.append(w)
        used += len(w)
    return header + '\n'.join(selected)


def sample_human_timeline(raw_text: str, max_chars: int = 22000) -> str:
    """Keep census/header tables plus evenly spaced chronological human messages."""
    marker = '## Chronological Direct Human Messages'
    idx = raw_text.find(marker)
    if idx == -1 or len(raw_text) <= max_chars:
        return raw_text[:max_chars]
    header = raw_text[:idx + len(marker) + 1]
    body = raw_text[idx + len(marker) + 1:]
    entries = re.split(r'(?=^- \*\*\d{4}-\d{2}-\d{2})', body, flags=re.M)
    budget = max_chars - len(header)
    if budget <= 1000 or len(entries) <= 1:
        return raw_text[:max_chars]
    step = max(1, len(entries) // 45)
    picked: list[str] = []
    used = 0
    for i in range(0, len(entries), step):
        e = entries[i].strip()
        if not e:
            continue
        if len(e) > 550:
            e = e[:540].rstrip() + ' ...'
        if used + len(e) + 2 > budget:
            break
        picked.append(e)
        used += len(e) + 2
    return header + '\n\n' + '\n\n'.join(picked)


def build_dossier_prompt(dossier_dir: Path, manifest: dict[str, Any]) -> str:
    auth_manifest = {
        'slug': manifest.get('slug'),
        'projects': manifest.get('query', {}).get('projects'),
        'date_range': manifest.get('date_range'),
        'sessions': manifest.get('sessions'),
        'turns': manifest.get('turns'),
        'tokens': manifest.get('tokens'),
        'costs': {
            'list_price_usd_total': manifest.get('costs', {}).get('list_price_usd_total'),
            'list_price_usd_exact': manifest.get('costs', {}).get('list_price_usd_exact'),
            'list_price_usd_estimated': manifest.get('costs', {}).get('list_price_usd_estimated'),
            'recorded_cost_usd_total': manifest.get('costs', {}).get('recorded_cost_usd_total'),
            'opencode_claude_code_provider_usd': manifest.get('costs', {}).get('opencode_claude_code_provider_usd'),
        },
        'tools': manifest.get('tools'),
        'artifacts': manifest.get('artifacts'),
    }
    costs_md = (dossier_dir / '03-costs-and-spends.md').read_text(encoding='utf-8')[:18000]
    errors_md = (dossier_dir / '04-errors-and-tools.md').read_text(encoding='utf-8')[:16000]
    artifacts_md = (dossier_dir / '02-artifacts-and-rules.md').read_text(encoding='utf-8')[:24000]
    steering_md = sample_steering_windows((dossier_dir / '05-steering-windows.md').read_text(encoding='utf-8'), 58000)
    timeline_md = sample_human_timeline((dossier_dir / '01-human-timeline.md').read_text(encoding='utf-8'), 20000)

    return '\n\n'.join([
        '=== AUTHORITATIVE MANIFEST (USE THESE EXACT NUMBERS) ===\n' + json.dumps(auth_manifest, indent=2),
        '=== 03-COSTS-AND-SPENDS ===\n' + costs_md,
        '=== 04-ERRORS-AND-TOOLS ===\n' + errors_md,
        '=== 02-ARTIFACTS-AND-RULES ===\n' + artifacts_md,
        '=== 05-STEERING-WINDOWS (BOTH-SIDES CONTEXT) ===\n' + steering_md,
        '=== 01-HUMAN-TIMELINE (CENSUS + SAMPLED DIRECT HUMAN TURNS) ===\n' + timeline_md,
    ])


def fetch_turn_ground_truth(lake_db: Path, citations: list[tuple[str, int]], max_turns: int = 16) -> str:
    """Fetch exact origin_kind, role, timestamp, and verbatim text for cited turns."""
    uniq: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for pair in citations:
        if pair not in seen:
            seen.add(pair)
            uniq.append(pair)
        if len(uniq) >= max_turns:
            break
    if not uniq:
        return '(no citations fetched)'

    con = open_ro(lake_db)
    lines: list[str] = []
    try:
        for sk, seq in uniq:
            row = con.execute(
                'SELECT turn_id, role, origin_kind, origin_detail, timestamp, text_preview '
                'FROM turns WHERE session_key = ? AND seq = ?',
                (sk, seq),
            ).fetchone()
            if row is None:
                lines.append(f'- [{sk}#{seq}]: DOES NOT EXIST in session-lake.sqlite')
                continue
            parts: list[str] = []
            for b in con.execute(
                'SELECT text FROM blocks WHERE turn_id = ? AND text IS NOT NULL ORDER BY ordinal ASC',
                (int(row['turn_id']),),
            ):
                if b['text']:
                    parts.append(b['text'])
            body = '\n'.join(parts) or (row['text_preview'] or '')
            body_clip = re.sub(r'\s+', ' ', body).strip()[:900]
            lines.append(
                f"- [{sk}#{seq}] ts={row['timestamp']} role={row['role']} "
                f"origin_kind={row['origin_kind']} ({row['origin_detail'] or ''}): {body_clip}"
            )
    finally:
        con.close()
    return '\n'.join(lines)


def build_repair_prompt(
    draft_md: str,
    problems: list[dict[str, str]],
    manifest: dict[str, Any],
    lake_db: Path,
    audit_defects: list[str] | None = None,
) -> str:
    offending_cites: list[tuple[str, int]] = []
    for p in problems:
        for m in CITATION_RE.finditer(p.get('message', '')):
            offending_cites.append((m.group(1), int(m.group(2))))
    for d in (audit_defects or []):
        for m in CITATION_RE.finditer(d):
            offending_cites.append((m.group(1), int(m.group(2))))

    gt_block = fetch_turn_ground_truth(lake_db, offending_cites, max_turns=14) if offending_cites else '(none)'
    prob_lines = '\n'.join(f"- [{p['code']}] {p['message']}" for p in problems[:45]) or '(none)'
    audit_lines = '\n'.join(f'- {d}' for d in (audit_defects or [])) or '(none)'

    exact_nums = {
        'Total project sessions': manifest['sessions']['project_total'],
        'Total list-price cost': f"${manifest['costs']['list_price_usd_total']:,.2f}",
        'Total raw tokens': manifest['tokens']['total_raw_tokens'],
        'Cache read tokens': manifest['tokens']['cache_read_tokens'],
        'Billed output tokens': manifest['tokens']['billed_output_tokens'],
        'Total input tokens': manifest['tokens']['input_tokens'],
    }
    exact_line = (
        f"Total project sessions: {exact_nums['Total project sessions']:,}; "
        f"Total list-price cost: {exact_nums['Total list-price cost']}; "
        f"Total raw tokens: {exact_nums['Total raw tokens']:,}; "
        f"Cache read tokens: {exact_nums['Cache read tokens']:,}; "
        f"Billed output tokens: {exact_nums['Billed output tokens']:,}; "
        f"Total input tokens: {exact_nums['Total input tokens']:,}."
    )
    return (
        'Repair ALL listed gate/audit defects in the Spec v2.1 report below while preserving valid sections and citations.\n'
        'Output ONLY the full repaired Markdown report (no preamble, no outer code fence).\n\n'
        f'=== AUTHORITATIVE MANIFEST LINE (COPY VERBATIM INTO In short) ===\n{exact_line}\n\n'
        f'=== CHECK_EXTRACTION.PY FAILURES ({len(problems)}) ===\n{prob_lines}\n\n'
        f'=== BLIND AUDIT DEFECTS ===\n{audit_lines}\n\n'
        f'=== GROUND-TRUTH RAW TURNS FOR FLAGGED CITATIONS ===\n{gt_block}\n\n'
        f'=== CURRENT DRAFT TO REPAIR ===\n{draft_md}'
    )


def run_blind_audit(
    base_url: str,
    audit_model: str,
    draft_md: str,
    manifest: dict[str, Any],
    lake_db: Path,
) -> dict[str, Any]:
    # Prioritize citations in Steering events and What the user did, plus sample from rest
    cites = [(m.group(1), int(m.group(2))) for m in CITATION_RE.finditer(draft_md)]
    gt_turns = fetch_turn_ground_truth(lake_db, cites, max_turns=14)
    auth_nums = {
        'slug': manifest['slug'],
        'project_sessions': manifest['sessions']['project_total'],
        'list_price_usd_total': manifest['costs']['list_price_usd_total'],
        'tokens': manifest['tokens'],
        'date_range': manifest['date_range'],
    }
    user_prompt = (
        f'=== AUTHORITATIVE MANIFEST ===\n{json.dumps(auth_nums, indent=2)}\n\n'
        f'=== SAMPLED RAW GROUND-TRUTH TURNS FROM SESSION-LAKE ===\n{gt_turns}\n\n'
        f'=== EXTRACTION REPORT TO AUDIT ===\n{draft_md}'
    )
    resp = chat_complete(base_url, audit_model, BLIND_AUDIT_SYSTEM, user_prompt, max_tokens=600, temperature=0.0, timeout=180)
    raw = resp['content']
    verdict = 'PARSE_ERROR'
    defects: list[str] = []
    summary = raw[:200]
    m = re.search(r'\{.*\}', raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            verdict = str(obj.get('verdict', 'PARSE_ERROR')).upper()
            raw_def = obj.get('defects') or []
            defects = [str(x) for x in raw_def] if isinstance(raw_def, list) else [str(raw_def)]
            summary = str(obj.get('summary') or obj.get('reason') or '')
        except ValueError:
            pass
    return {
        'model': audit_model,
        'verdict': verdict,
        'defects': defects,
        'summary': summary,
        'elapsed_s': resp['elapsed_s'],
        'raw': raw[:600],
    }


def quarantine_project(
    quarantine_dir: Path,
    slug: str,
    reason_code: str,
    draft_md: str | None,
    details: dict[str, Any],
) -> Path:
    qdir = quarantine_dir / slug
    qdir.mkdir(parents=True, exist_ok=True)
    if draft_md:
        (qdir / 'draft-last.md').write_text(draft_md + '\n', encoding='utf-8')
    payload = {
        'slug': slug,
        'status': 'QUARANTINED',
        'reason_code': reason_code,
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        **details,
    }
    (qdir / 'failure.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return qdir


def process_project(
    spec: dict[str, Any],
    *,
    lake_db: Path,
    fts_db: Path,
    dossiers_dir: Path,
    out_dir: Path,
    quarantine_dir: Path,
    llama_swap_url: str,
    draft_model: str,
    audit_model: str,
    max_repairs: int,
    skip_dossier: bool,
) -> dict[str, Any]:
    slug = spec['name']
    phases = int(spec.get('phases', 1))
    dossier_dir = dossiers_dir / slug
    manifest_path = dossier_dir / 'manifest.json'
    t_start = time.time()

    print(f'\n==================== [{slug}] ====================', flush=True)
    if skip_dossier and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        print(f'[{slug}] Reusing existing dossier ({manifest["sessions"]["project_total"]:,} sessions)', flush=True)
    else:
        print(f'[{slug}] Building dossier for projects={spec["projects"]} chief_query={spec.get("chief_query")!r}...', flush=True)
        manifest = run_build_dossier(spec, dossier_dir, lake_db, fts_db)
        print(
            f'[{slug}] Dossier ready: sessions={manifest["sessions"]["project_total"]:,}, '
            f'direct_human={manifest["turns"]["human_subclasses"]["direct_typed_unique"]:,}, '
            f'list_price=${manifest["costs"]["list_price_usd_total"]:,.2f}, '
            f'windows={manifest["steering_windows"]["emitted_count"]}',
            flush=True,
        )

    if manifest['sessions']['project_total'] == 0:
        qdir = quarantine_project(quarantine_dir, slug, 'empty_dossier', None, {'spec': spec})
        return {'slug': slug, 'status': 'QUARANTINED', 'reason_code': 'empty_dossier', 'quarantine_dir': str(qdir)}

    dossier_prompt = build_dossier_prompt(dossier_dir, manifest)
    print(f'[{slug}] Drafting Spec v2.1 via {draft_model} (prompt={len(dossier_prompt):,} chars)...', flush=True)

    work_dir = quarantine_dir / '_work'
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_md = work_dir / f'{slug}-candidate.md'

    draft_resp = chat_complete(llama_swap_url, draft_model, SPEC_V21_SYSTEM, dossier_prompt, max_tokens=10000, temperature=0.0)
    draft_md = strip_outer_fence(draft_resp['content'])
    tmp_md.write_text(draft_md + '\n', encoding='utf-8')
    gate = run_check_extraction(tmp_md, manifest_path, lake_db, phases=phases)
    print(
        f'[{slug}] Initial draft ({draft_resp["elapsed_s"]}s, finish={draft_resp["finish_reason"]}, '
        f'words={gate["total_words"]}/{gate["word_cap"]}): gate_ok={gate["ok"]} '
        f'(problems={len(gate["problems"])}, cites={gate["citations_checked"]}, quotes={gate["quotes_checked"]})',
        flush=True,
    )

    repairs_used = 0
    while not gate['ok'] and repairs_used < max_repairs:
        repairs_used += 1
        print(f'[{slug}] Repair pass {repairs_used}/{max_repairs} ({len(gate["problems"])} gate problems)...', flush=True)
        repair_prompt = build_repair_prompt(draft_md, gate['problems'], manifest, lake_db)
        rep = chat_complete(llama_swap_url, draft_model, SPEC_V21_SYSTEM, repair_prompt, max_tokens=10000, temperature=0.0)
        draft_md = strip_outer_fence(rep['content'])
        tmp_md.write_text(draft_md + '\n', encoding='utf-8')
        gate = run_check_extraction(tmp_md, manifest_path, lake_db, phases=phases)
        print(
            f'[{slug}] Repair {repairs_used} done ({rep["elapsed_s"]}s, words={gate["total_words"]}/{gate["word_cap"]}): '
            f'gate_ok={gate["ok"]} (problems={len(gate["problems"])})',
            flush=True,
        )

    if not gate['ok']:
        qdir = quarantine_project(
            quarantine_dir, slug, 'gate_failed_after_repairs', draft_md,
            {'spec': spec, 'repairs_used': repairs_used, 'gate': gate, 'dossier_dir': str(dossier_dir)},
        )
        print(f'[{slug}] QUARANTINED (gate_failed_after_repairs) -> {qdir}', flush=True)
        return {
            'slug': slug, 'status': 'QUARANTINED', 'reason_code': 'gate_failed_after_repairs',
            'repairs_used': repairs_used, 'problem_count': len(gate['problems']),
            'quarantine_dir': str(qdir), 'elapsed_s': round(time.time() - t_start, 2),
        }

    # Blind second-family audit via qwen4-35b
    print(f'[{slug}] Running blind audit via {audit_model}...', flush=True)
    audit = run_blind_audit(llama_swap_url, audit_model, draft_md, manifest, lake_db)
    print(f'[{slug}] Blind audit ({audit["elapsed_s"]}s): verdict={audit["verdict"]} — {audit["summary"][:120]}', flush=True)

    # Allow 1 audit-driven repair if we haven't exhausted max_repairs yet
    if audit['verdict'] == 'REJECT' and repairs_used < max_repairs:
        repairs_used += 1
        print(f'[{slug}] Audit-triggered repair pass {repairs_used}/{max_repairs}...', flush=True)
        repair_prompt = build_repair_prompt(draft_md, [], manifest, lake_db, audit_defects=audit['defects'])
        rep = chat_complete(llama_swap_url, draft_model, SPEC_V21_SYSTEM, repair_prompt, max_tokens=10000, temperature=0.0)
        draft_md = strip_outer_fence(rep['content'])
        tmp_md.write_text(draft_md + '\n', encoding='utf-8')
        gate = run_check_extraction(tmp_md, manifest_path, lake_db, phases=phases)
        if not gate['ok']:
            qdir = quarantine_project(
                quarantine_dir, slug, 'gate_failed_after_audit_repair', draft_md,
                {'spec': spec, 'repairs_used': repairs_used, 'gate': gate, 'prior_audit': audit},
            )
            print(f'[{slug}] QUARANTINED (gate_failed_after_audit_repair) -> {qdir}', flush=True)
            return {
                'slug': slug, 'status': 'QUARANTINED', 'reason_code': 'gate_failed_after_audit_repair',
                'repairs_used': repairs_used, 'problem_count': len(gate['problems']),
                'quarantine_dir': str(qdir), 'elapsed_s': round(time.time() - t_start, 2),
            }
        audit = run_blind_audit(llama_swap_url, audit_model, draft_md, manifest, lake_db)
        print(f'[{slug}] Re-audit ({audit["elapsed_s"]}s): verdict={audit["verdict"]} — {audit["summary"][:120]}', flush=True)

    if audit['verdict'] != 'PASS':
        reason = 'blind_audit_rejected' if audit['verdict'] == 'REJECT' else 'blind_audit_parse_error'
        qdir = quarantine_project(
            quarantine_dir, slug, reason, draft_md,
            {'spec': spec, 'repairs_used': repairs_used, 'gate': gate, 'audit': audit, 'dossier_dir': str(dossier_dir)},
        )
        print(f'[{slug}] QUARANTINED ({reason}) -> {qdir}', flush=True)
        return {
            'slug': slug, 'status': 'QUARANTINED', 'reason_code': reason,
            'repairs_used': repairs_used, 'audit': audit,
            'quarantine_dir': str(qdir), 'elapsed_s': round(time.time() - t_start, 2),
        }

    # Promote verified output!
    out_dir.mkdir(parents=True, exist_ok=True)
    final_md = out_dir / f'{slug}-v2.1.md'
    final_md.write_text(draft_md + '\n', encoding='utf-8')
    # Re-verify final promoted path cleanly
    final_gate = run_check_extraction(final_md, manifest_path, lake_db, phases=phases)
    audit_meta = {
        'slug': slug,
        'status': 'PASS',
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'spec': spec,
        'draft_model': draft_model,
        'audit_model': audit_model,
        'repairs_used': repairs_used,
        'elapsed_s': round(time.time() - t_start, 2),
        'output_path': str(final_md),
        'dossier_dir': str(dossier_dir),
        'gate': {k: v for k, v in final_gate.items() if k != 'problems'},
        'audit': audit,
    }
    meta_path = out_dir / f'{slug}-v2.1.audit.json'
    meta_path.write_text(json.dumps(audit_meta, indent=2) + '\n', encoding='utf-8')
    stale_q = quarantine_dir / slug
    if stale_q.exists():
        import shutil
        shutil.rmtree(stale_q, ignore_errors=True)
    print(f'[{slug}] PROMOTED -> {final_md} (elapsed={audit_meta["elapsed_s"]}s)', flush=True)
    return audit_meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Local batch Spec v2.1 extraction runner via llama-swap.')
    ap.add_argument('--batch', default=None, help='JSON file with list of {name, projects, phases, chief_query, chief_projects}')
    ap.add_argument('--name', default=None, help='Single-project slug')
    ap.add_argument('--projects', nargs='+', default=None, help='Single-project sessions.project_name values')
    ap.add_argument('--chief-query', default=None, help='Optional chief FTS query for single project')
    ap.add_argument('--chief-projects', nargs='+', default=None, help='Coordination projects --chief-query searches')
    ap.add_argument('--phases', type=int, default=1, help='Phase count for single project (word cap)')
    ap.add_argument('--draft-model', default=site().extract.get('draft_model'), help='llama-swap model for drafting & repair (default: site config)')
    ap.add_argument('--audit-model', default=site().extract.get('audit_model'), help='llama-swap second-family model for blind audit (default: site config)')
    ap.add_argument('--llama-swap-url', default=DEFAULT_LLAMA_SWAP, help='llama-swap base URL')
    ap.add_argument('--max-repairs', type=int, default=2, help='Max targeted repair passes per project')
    ap.add_argument('--skip-dossier', action='store_true', help='Reuse existing dossier if manifest.json exists')
    ap.add_argument('--no-unload', action='store_true', help='Do not call /unload on llama-swap after batch')
    ap.add_argument('--lake-db', default=str(DEFAULT_LAKE_DB))
    ap.add_argument('--fts-db', default=str(DEFAULT_FTS_DB))
    ap.add_argument('--dossiers-dir', default=str(DEFAULT_DOSSIERS_DIR))
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    ap.add_argument('--quarantine-dir', default=None)
    return ap.parse_args(argv)


def check_specs(specs: Any) -> str | None:
    """Return the first problem. Names become directories that a later pass may delete."""
    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        return 'the batch must be a list of objects'
    for spec in specs:
        name = spec.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
            return f'invalid name {name!r}: use letters, digits, ".", "_" or "-"'
        for key in ('projects', 'chief_projects'):
            value = spec.get(key)
            if not (value is None and key == 'chief_projects') and not (
                    isinstance(value, list) and value and all(isinstance(x, str) and x for x in value)):
                return f'{name}: {key} must be a non-empty list of project names'
        if spec.get('chief_query') and not spec.get('chief_projects'):
            return f'{name}: chief_query needs chief_projects, the coordination projects to search'
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch:
        specs = json.loads(Path(args.batch).read_text(encoding='utf-8'))
    elif args.name and args.projects:
        specs = [{'name': args.name, 'projects': args.projects, 'phases': args.phases,
                  'chief_query': args.chief_query, 'chief_projects': args.chief_projects}]
    else:
        print('ERROR: specify either --batch <file.json> or --name <slug> --projects <p1>...', file=sys.stderr)
        return 2

    problem = check_specs(specs)
    if not args.draft_model or not args.audit_model:
        problem = problem or 'set --draft-model and --audit-model, or both under [extract] in the site config'
    elif args.draft_model == args.audit_model:
        problem = problem or 'the audit model must differ from the draft model'
    if problem:
        print(f'ERROR: {problem}', file=sys.stderr)
        return 2

    lake_db = Path(args.lake_db)
    fts_db = Path(args.fts_db)
    out_dir = Path(args.out_dir)
    quarantine_dir = Path(args.quarantine_dir) if args.quarantine_dir else (out_dir / '_quarantine')
    dossiers_dir = Path(args.dossiers_dir)

    if not lake_db.exists():
        print(f'FATAL: lake DB missing at {lake_db}', file=sys.stderr)
        return 2

    try:
        models = check_llama_swap(args.llama_swap_url)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'FATAL: {exc}', file=sys.stderr)
        return 2
    for req_m in (args.draft_model, args.audit_model):
        if req_m not in models:
            print(f'FATAL: model {req_m!r} not served by llama-swap (available: {models})', file=sys.stderr)
            return 2

    results: list[dict[str, Any]] = []
    try:
        for spec in specs:
            try:
                res = process_project(
                    spec,
                    lake_db=lake_db,
                    fts_db=fts_db,
                    dossiers_dir=dossiers_dir,
                    out_dir=out_dir,
                    quarantine_dir=quarantine_dir,
                    llama_swap_url=args.llama_swap_url,
                    draft_model=args.draft_model,
                    audit_model=args.audit_model,
                    max_repairs=args.max_repairs,
                    skip_dossier=args.skip_dossier,
                )
                results.append(res)
            except ServiceUnavailableError as exc:
                print(f'FATAL infrastructure error — halting batch: {exc}', file=sys.stderr)
                return 2
            except Exception as exc:
                qdir = quarantine_project(quarantine_dir, spec['name'], 'runtime_error', None, {'spec': spec, 'error': str(exc)})
                print(f'[{spec["name"]}] QUARANTINED (runtime_error: {exc}) -> {qdir}', flush=True)
                results.append({'slug': spec['name'], 'status': 'QUARANTINED', 'reason_code': 'runtime_error', 'error': str(exc)})
    finally:
        if not args.no_unload:
            unload_llama_swap(args.llama_swap_url)
            print('\nUnloaded llama-swap models.', flush=True)

    summary_path = out_dir / 'batch-run-summary.json'
    summary = {
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'draft_model': args.draft_model,
        'audit_model': args.audit_model,
        'total': len(results),
        'passed': sum(1 for r in results if r.get('status') == 'PASS'),
        'quarantined': sum(1 for r in results if r.get('status') == 'QUARANTINED'),
        'results': results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'\nBatch complete: {summary["passed"]}/{summary["total"]} PASS, {summary["quarantined"]} QUARANTINED -> {summary_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
