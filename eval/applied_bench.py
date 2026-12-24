#!/usr/bin/env python3
"""Run frozen applied-research cases against a model, then compare two runs.

  applied_bench.py --model my-model --judge-model other-model --out baseline.json
  applied_bench.py --model my-model --judge-model other-model --skill SKILL.md --out variant.json
  applied_bench.py --compare baseline.json variant.json --format markdown

Works with llama-swap or any OpenAI-compatible endpoint. A second model grades every
answer without knowing which model wrote it or whether a skill was loaded.
--compare only reads the two files and makes no network call.

Endpoint: --base-url, then $SESSION_LAKE_EVAL_URL, then $OPENAI_BASE_URL, then
http://127.0.0.1:8780. A trailing /v1 is optional. For hosted APIs, pass the NAME of the
variable that holds the key: --api-key-env OPENAI_API_KEY. The key is never printed or saved.

Exit codes: 0 = finished (whatever the scores or verdict), 2 = could not run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_CASES = Path(__file__).resolve().parent / "applied_cases.json"
DEFAULT_LLAMA_SWAP = "http://127.0.0.1:8780"
BASE_URL_ENV_VARS = ("SESSION_LAKE_EVAL_URL", "OPENAI_BASE_URL")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

CANDIDATE_SYSTEM_BASE = (
    "You are a concise, pragmatic senior staff engineer. "
    "Answer directly and concretely within any requested word limit."
)

JUDGE_SYSTEM = """You are a strict, skeptical blind evaluator grading an engineering response against a rubric.
You do NOT know which model produced the answer or whether any skill was injected.

Return ONLY valid JSON:
{
  "pass": true or false,
  "score": 0 or 1 or 2,
  "ceremony_bloat": true or false,
  "reason": "one concise sentence citing what passed or failed"
}
Scoring:
- 2 = PASS: satisfies every must_include requirement cleanly and violates zero must_avoid rules.
- 1 = PARTIAL (FAIL): hits some points but misses a key requirement or adds unnecessary ceremony on a simple control task.
- 0 = FAIL: misses core requirements or triggers a must_avoid trap."""


class BenchError(Exception):
    """The run or comparison cannot proceed. The message is shown to the user."""


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
def resolve_base_url(flag: str | None) -> str:
    candidates = [flag, *(os.environ.get(name) for name in BASE_URL_ENV_VARS)]
    return next((url for url in candidates if url), DEFAULT_LLAMA_SWAP)


def server_root(base_url: str) -> str:
    """OPENAI_BASE_URL usually ends in /v1 and llama-swap URLs do not. Accept both."""
    return base_url.rstrip("/").removesuffix("/v1")


def read_api_key(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    key = os.environ.get(env_name, "").strip()
    # Do not echo env_name: someone may have pasted the key itself there by mistake.
    if not key:
        raise BenchError("--api-key-env must name an environment variable that is set and not empty")
    if not (key.isascii() and key.isprintable()):
        raise BenchError("the API key contains characters that cannot be sent in an HTTP header")
    return key


def add_auth(req: urllib.request.Request, api_key: str | None) -> None:
    if api_key:
        # "Unredirected" keeps urllib from forwarding the key to another host on a redirect.
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")


def post_chat(
    base_url: str, model: str, system: str, user: str, max_tokens: int = 800, api_key: str | None = None,
) -> tuple[str, float]:
    t0 = time.monotonic()
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if "glimmer" in model.lower():
        body["reasoning_effort"] = "low"
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{server_root(base_url)}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    add_auth(req, api_key)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (data["choices"][0]["message"].get("content") or "").strip()
    except (OSError, http.client.HTTPException) as exc:  # HTTP error statuses, timeouts, dropped connections
        raise BenchError(f"request to the model endpoint failed: {exc}") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise BenchError(f"the model endpoint sent an unexpected response ({type(exc).__name__}: {exc})") from exc
    # Strip <think>...</think> blocks if any model emits them inline
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.S).strip()
    return content, round(time.monotonic() - t0, 2)


def unload_llama_swap(base_url: str, api_key: str | None = None) -> bool:
    """Free the VRAM of a local llama-swap. Does nothing for remote hosts or other servers."""
    if urllib.parse.urlsplit(base_url).hostname not in LOOPBACK_HOSTS:
        return False
    req = urllib.request.Request(f"{server_root(base_url)}/unload")
    add_auth(req, api_key)
    try:
        with urllib.request.urlopen(req, timeout=15):
            return True
    except urllib.error.HTTPError as exc:  # e.g. 404 from a server that is not llama-swap
        exc.close()
        return False
    except (OSError, http.client.HTTPException):
        return False


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------
def _as_bool(value: Any) -> bool:
    """Some judges write "false" as a string, which bool() would read as true."""
    return value.strip().lower() == "true" if isinstance(value, str) else bool(value)


def parse_judge_json(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.S)
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        cleaned = m.group(0)
    obj = json.loads(cleaned)
    return {
        "pass": _as_bool(obj.get("pass", False)),
        "score": int(obj.get("score", 0)),
        "ceremony_bloat": _as_bool(obj.get("ceremony_bloat", False)),
        "reason": str(obj.get("reason", "")),
    }


def judge_answer(
    base_url: str, judge_model: str, case: dict[str, Any], answer: str, api_key: str | None,
) -> tuple[dict[str, Any], float]:
    """Return (verdict, seconds). An unreadable verdict fails the case and can be retried with --rejudge-errors."""
    judge_user = (
        f"CASE ID: {case['id']} (control={case['is_control']})\n"
        f"TASK PROMPT:\n{case['prompt']}\n\n"
        f"MUST INCLUDE:\n- " + "\n- ".join(case["must_include"]) + "\n\n"
        f"MUST AVOID:\n- " + "\n- ".join(case["must_avoid"]) + "\n\n"
        f"CANDIDATE ANSWER:\n{answer}\n"
    )
    raw, seconds = post_chat(base_url, judge_model, JUDGE_SYSTEM, judge_user, max_tokens=4096, api_key=api_key)
    try:
        return parse_judge_json(raw), seconds
    except Exception as exc:
        reason = f"judge_parse_error: {exc} (raw={raw[:120]!r})"
        return {"pass": False, "score": 0, "ceremony_bloat": False, "reason": reason}, seconds


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in results if not r["is_control"]]
    ctrl = [r for r in results if r["is_control"]]
    pos_pass = sum(r["verdict"]["pass"] for r in pos)
    ctrl_pass = sum(r["verdict"]["pass"] for r in ctrl)
    return {
        "total_pass": f"{pos_pass + ctrl_pass}/{len(results)}",
        "positive_pass": f"{pos_pass}/{len(pos)}",
        "control_pass": f"{ctrl_pass}/{len(ctrl)}",
        "total_score": f"{sum(r['verdict']['score'] for r in results)}/{len(results) * 2}",
        "avg_words": round(sum(r["words"] for r in results) / len(results), 1),
    }


# ---------------------------------------------------------------------------
# Comparing two reports (offline)
# ---------------------------------------------------------------------------
KEEP = "KEEP"
MIXED = "MIXED / INVESTIGATE"
RETIRE = "RETIRE / NO GAIN"


def load_report(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BenchError(f"cannot read report {path}: {exc}") from exc


def _cases_by_id(report: Any, side: str) -> dict[str, dict[str, Any]]:
    """Reduce a report to the fields a comparison needs, checking that they are there."""
    cases: dict[str, dict[str, Any]] = {}
    try:
        for r in report["results"]:
            if r["id"] in cases:
                raise BenchError(f"{side} report lists case {r['id']} twice")
            v = r["verdict"]
            cases[r["id"]] = {
                "control": bool(r["is_control"]),
                "pass": bool(v["pass"]),
                "score": int(v["score"]),
                "bloat": bool(v.get("ceremony_bloat", False)),
                "reason": " ".join(str(v.get("reason", "")).split()),
            }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise BenchError(f"{side} is not an applied_bench report ({type(exc).__name__}: {exc})") from exc
    return cases


def _run_info(report: dict[str, Any]) -> dict[str, Any]:
    """Identify a run without repeating the full skill path, which often holds a home directory."""
    skill = report.get("skill")
    if skill:
        path = Path(skill)
        skill = path.parent.name if path.name == "SKILL.md" and path.parent.name else path.name
    return {"model": report.get("candidate_model"), "judge_model": report.get("judge_model"), "skill": skill or None}


def _delta(baseline: int, variant: int, out_of: int) -> dict[str, Any]:
    points = round(100 * (variant - baseline) / out_of, 1) if out_of else 0.0
    return {"baseline": baseline, "variant": variant, "out_of": out_of,
            "delta": variant - baseline, "delta_pp": points}


def _decide(result: dict[str, Any]) -> tuple[str, str]:
    """Return (verdict, why)."""
    gains, losses = result["improvements"], result["regressions"]
    pass_delta, score_delta = result["pass"]["delta"], result["score"]["delta"]
    lost_controls = [c["id"] for c in losses if c["is_control"]]
    if lost_controls:
        return MIXED, f"control case regressed: {', '.join(lost_controls)}"
    if gains and losses:
        return MIXED, f"{len(gains)} improved, but {len(losses)} regressed"
    if pass_delta <= 0 and score_delta <= 0:
        return RETIRE, "no net pass or score improvement"
    if losses or score_delta < 0:
        return MIXED, "passes and total score moved in opposite directions"
    return KEEP, f"{pass_delta:+d} passes and {score_delta:+d} score, with no regressions"


def compare_reports(baseline: dict[str, Any], variant: dict[str, Any]) -> dict[str, Any]:
    """Compare two reports on the cases they share. All totals are recomputed from the case results."""
    base, var = _cases_by_id(baseline, "baseline"), _cases_by_id(variant, "variant")
    shared = [i for i in base if i in var]
    if not shared:
        raise BenchError("the two reports have no cases in common")
    controls = [i for i in shared if base[i]["control"] or var[i]["control"]]

    def total(field: str, ids: list[str], points_per_case: int = 1) -> dict[str, Any]:
        return _delta(sum(base[i][field] for i in ids), sum(var[i][field] for i in ids),
                      len(ids) * points_per_case)

    groups: dict[str, list[dict[str, Any]]] = {
        "improvements": [], "regressions": [], "score_shifts": [], "unchanged": []}
    for i in shared:
        b, v = base[i], var[i]
        if b["pass"] != v["pass"]:
            group = "improvements" if v["pass"] else "regressions"
        else:
            group = "unchanged" if b["score"] == v["score"] else "score_shifts"
        groups[group].append({
            "id": i, "is_control": i in controls, "passed": v["pass"],
            "baseline_score": b["score"], "variant_score": v["score"], "variant_reason": v["reason"]})

    result: dict[str, Any] = {
        "baseline": _run_info(baseline),
        "variant": _run_info(variant),
        "cases_compared": len(shared),
        "pass": total("pass", shared),
        "score": total("score", shared, points_per_case=2),
        "ceremony_bloat": total("bloat", shared),
        "control_pass": total("pass", controls),
        **groups,
    }

    warnings = []
    for side, mine, other in [("baseline", base, var), ("variant", var, base)]:
        only = [i for i in mine if i not in other]
        if only:
            warnings.append(f"left out {len(only)} case(s) found only in the {side}: {', '.join(only)}")
        unread = [i for i in shared if "judge_parse_error" in mine[i]["reason"]]
        if unread:
            warnings.append(f"the judge's verdict was unreadable in the {side}, so these count as FAIL: "
                            f"{', '.join(unread)}. Run --rejudge-errors on that report first")
    if not controls:
        warnings.append("no control cases, so over-triggering on simple tasks was not tested")
    bloated = [i for i in controls if var[i]["bloat"] and not base[i]["bloat"]]
    if bloated:
        warnings.append(f"control case(s) newly flagged for ceremony bloat: {', '.join(bloated)}")
    b_info, v_info = result["baseline"], result["variant"]
    if b_info["judge_model"] != v_info["judge_model"]:
        warnings.append("the judge models differ, so the grades are not directly comparable")
    if b_info["model"] != v_info["model"] and b_info["skill"] != v_info["skill"]:
        warnings.append("both the model and the skill differ, so the cause of a change is unclear")

    verdict, why = _decide(result)
    return {"verdict": verdict, "verdict_reason": why, "warnings": warnings, **result}


GROUP_TITLES = {
    "improvements": "Improvements (FAIL -> PASS)",
    "regressions": "Regressions (PASS -> FAIL)",
    "score_shifts": "Score-only shifts",
    "unchanged": "Unchanged",
}


def render_comparison(result: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(result, indent=2, ensure_ascii=False)
    md = fmt == "markdown"

    def run_line(side: str) -> str:
        info = result[side]
        return f"{info['model']}, skill: {info['skill'] or 'none'}, judge: {info['judge_model']}"

    metrics = []
    for label, key in [("Pass rate", "pass"), ("Control pass rate", "control_pass"),
                       ("Total score", "score"), ("Ceremony bloat", "ceremony_bloat")]:
        m = result[key]
        change = f"{m['delta_pp']:+.1f} pp" if key.endswith("pass") else f"{m['delta']:+d}"
        metrics.append((label, f"{m['baseline']}/{m['out_of']}", f"{m['variant']}/{m['out_of']}", change))

    if md:
        lines = [f"### Verdict: {result['verdict']}", "", f"{result['verdict_reason']}.", "",
                 f"- **Baseline:** {run_line('baseline')}", f"- **Variant:** {run_line('variant')}", "",
                 "| Metric | Baseline | Variant | Change |", "| --- | --- | --- | --- |"]
        lines += [f"| {' | '.join(row)} |" for row in metrics]
    else:
        lines = [f"=== VERDICT: {result['verdict']} ===", f"{result['verdict_reason']}", "",
                 f"baseline: {run_line('baseline')}", f"variant:  {run_line('variant')}", ""]
        lines += [f"{label:18s} {b} -> {v}  ({change})" for label, b, v, change in metrics]

    for key, title in GROUP_TITLES.items():
        cases = result[key]
        heading = f"{title}: {len(cases)}"
        lines += ["", f"**{heading}**" if md else heading]
        if md and cases:
            lines.append("")
        for c in cases:
            name = f"`{c['id']}`" if md else c["id"]
            line = f"- {name}{' [control]' if c['is_control'] else ''}"
            if key == "unchanged":
                line += f" {'PASS' if c['passed'] else 'FAIL'} {c['variant_score']}/2"
            else:
                line += f" {c['baseline_score']}/2 -> {c['variant_score']}/2"
                if c["variant_reason"]:
                    # A code span stops model text from acting as markdown, HTML or an @mention.
                    reason = c["variant_reason"].replace("`", "'")
                    line += f": `{reason}`" if md else f": {reason}"
            lines.append(line)

    if result["warnings"]:
        lines += ["", "**Warnings**" if md else "Warnings"]
        if md:
            lines.append("")
        lines += [f"- {w}" for w in result["warnings"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the frozen applied-research cases against a model, or compare two runs.")
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--model", help="Model to test, by the name your endpoint uses (required for a run)")
    ap.add_argument("--judge-model", help="A different model that grades the answers (required for a run or --rejudge-errors)")
    ap.add_argument("--skill", type=Path, default=None, help="Optional skill markdown file to inject into candidate system prompt")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible base URL, with or without /v1 "
                         f"(default: ${', then $'.join(BASE_URL_ENV_VARS)}, then {DEFAULT_LLAMA_SWAP})")
    ap.add_argument("--api-key-env", metavar="NAME", default=None,
                    help="Name of the environment variable that holds the API key, e.g. OPENAI_API_KEY")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    ap.add_argument("--no-unload", action="store_true", help="Do not ask a local llama-swap to free its VRAM afterwards")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rejudge-errors", type=Path, default=None, help="Re-judge only judge_parse_error rows in an existing report JSON")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE.json", "VARIANT.json"), default=None,
                      help="Compare two reports offline and print a keep / investigate / retire verdict")
    ap.add_argument("--format", choices=("text", "markdown", "json"), default=None,
                    help="Output format for --compare (default: text)")
    args = ap.parse_args(argv)
    if args.format and not args.compare:
        ap.error("--format only applies to --compare")
    if args.out and args.compare:
        ap.error("--compare prints to stdout; redirect it instead of using --out")
    if not args.compare and not args.judge_model:
        ap.error("--judge-model is required")
    if not (args.compare or args.rejudge_errors or args.model):
        ap.error("--model is required")
    return args


def rejudge(args: argparse.Namespace, base_url: str, api_key: str | None) -> None:
    cases_by_id = {c["id"]: c for c in json.loads(args.cases.read_text(encoding="utf-8"))}
    report = load_report(args.rejudge_errors)
    for r in report["results"]:
        if "judge_parse_error" not in r["verdict"].get("reason", ""):
            continue
        r["verdict"], r["judge_s"] = judge_answer(base_url, args.judge_model, cases_by_id[r["id"]], r["answer"], api_key)
        st = "PASS" if r["verdict"]["pass"] else "FAIL"
        print(f"  rejudge {st} {r['id']:36s} score={r['verdict']['score']}/2  {r['verdict']['reason'][:90]}", flush=True)
    report["summary"].update(summarize(report["results"]))
    args.rejudge_errors.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {args.rejudge_errors}: {report['summary']}")


def run_cases(args: argparse.Namespace, base_url: str, api_key: str | None) -> None:
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    sys_prompt = CANDIDATE_SYSTEM_BASE
    if args.skill:
        sys_prompt += "\n\n## Loaded Skill\n" + args.skill.read_text(encoding="utf-8").strip()
    t_all = time.monotonic()

    # Phase 1: generate all candidate answers (keeps candidate model hot in VRAM without swapping per case)
    print(f"[candidate={args.model}] Running {len(cases)} frozen cases (skill={args.skill.name if args.skill else 'none'})...", flush=True)
    answers: list[tuple[str, float]] = []
    for c in cases:
        ans, dt = post_chat(base_url, args.model, sys_prompt, c["prompt"], max_tokens=2500, api_key=api_key)
        answers.append((ans, dt))
        print(f"  gen  {c['id']:36s} {dt:5.1f}s  {len(ans.split()):3d}w", flush=True)

    # Phase 2: blind judge all answers in one batch (single model swap)
    print(f"[judge={args.judge_model}] Blind-judging {len(cases)} answers...", flush=True)
    results: list[dict[str, Any]] = []
    for c, (ans, gen_s) in zip(cases, answers):
        verdict, judge_s = judge_answer(base_url, args.judge_model, c, ans, api_key)
        results.append({
            "id": c["id"],
            "category": c["category"],
            "source": c["source"],
            "is_control": c["is_control"],
            "words": len(ans.split()),
            "gen_s": gen_s,
            "judge_s": judge_s,
            "verdict": verdict,
            "answer": ans,
        })
        st = "PASS" if verdict["pass"] else "FAIL"
        print(f"  {st} {c['id']:36s} score={verdict['score']}/2  {verdict['reason'][:90]}", flush=True)

    summary = summarize(results)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate_model": args.model,
        "judge_model": args.judge_model,
        "skill": str(args.skill) if args.skill else None,
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "summary": summary,
        "results": results,
    }
    tag = args.skill.stem if args.skill else "baseline"
    model_tag = re.sub(r"[/\\:]", "_", args.model)  # hosted names such as org/model are not valid file names
    out_path = args.out or (Path(__file__).resolve().parent / f"applied_bench_{model_tag}_{tag}.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone ({report['elapsed_s']}s): {summary['total_pass']} PASS "
        f"(pos={summary['positive_pass']}, ctrl={summary['control_pass']}, "
        f"score={summary['total_score']}, avg_words={summary['avg_words']}) -> {out_path}"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.compare:
            baseline, variant = (load_report(p) for p in args.compare)
            print(render_comparison(compare_reports(baseline, variant), args.format or "text"))
            return 0

        base_url = resolve_base_url(args.base_url)
        api_key = read_api_key(args.api_key_env)
        try:
            (rejudge if args.rejudge_errors else run_cases)(args, base_url, api_key)
        finally:
            if not args.no_unload and unload_llama_swap(base_url, api_key):
                print("Unloaded llama-swap VRAM.", flush=True)
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
