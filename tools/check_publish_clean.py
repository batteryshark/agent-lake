#!/usr/bin/env python3
"""Scan a clean source distribution, including hidden files and extensionless scripts.

In the source checkout only, omit root Git metadata. Use --root for a complete
export scan. Scan before running tests or creating caches in the distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLOCKLIST_PATH = Path.home() / ".config" / "session-lake" / "publish-blocklist.txt"

# Only the reviewed, metadata-stripped logo may bypass UTF-8 inspection.
LOGO = "assets/agent-lake.png"
LOGO_SHA256 = "ddd2c3db1b9f72111890f8c3551e7a51cb45534db4081bbd194da4d89c4b2dab"

MUST_SCAN = {
    LOGO,
    "docs/development.md",
    "docs/guide.md",
    "docs/workloads.md",
    "docs/migration.md",
    "lake/cli.py",
    "lake/search/query.py",
    "lake/search/rerank.py",
    "lake/extraction/text.py",
    "config.example.toml",
    "lake/site_config.py",
    "tests/test_site_config.py",
    "lake/archive/sync_lake.py",
    "lake/extraction/run_workload.py",
    "lake/extraction/review.py",
    "lake/archive/schema.sql",
    "examples/retro/replay.py",
    "LICENSE",
    "demo",
    "bin/lake",
    "examples/demo/answer-grounded.md",
    "examples/demo/answer-invented-citation.md",
    "examples/demo/triage.json",
    "examples/demo/correction-wrong-verdict.md",
    "examples/demo/bench-baseline.json",
    "examples/demo/bench-variant.json",
    "examples/demo/conversation.json",
    "README.md",
    "tools/check_publish_clean.py",
    "eval/applied_bench.py",
    "eval/applied_cases.json",
    "tests/test_applied_bench.py",
    "workloads/eval-harvest.toml",
    "workloads/correction-follow-through.toml",
    "workloads/knowledge-article.toml",
    "workloads/project-handoff.toml",
    "workloads/retro.toml",
    "workloads/skill-proposal.toml",
    "workloads/value-triage.toml",
}

# Generic built-in privacy/path detectors (zero personal literals checked into the repo).
# Optional site-specific literals can be supplied via SESSION_LAKE_PUBLISH_BLOCKLIST or
# ~/.config/session-lake/publish-blocklist.txt (one literal per line; '#' comments ignored).
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("personal_home_path", re.compile(
        r"/(?:home|Users)/(?!user\b|example\b|alice\b|bob\b|runner\b|ci\b|app\b|root\b|you\b|<)[A-Za-z0-9._-]+",
        re.I,
    )),
    ("personal_mount_path", re.compile(r"/run/media/(?!user\b|<)[A-Za-z0-9._-]+", re.I)),
    ("private_ip", re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\.\d{1,3}\.\d{1,3}(?![\d.])")),
    ("private_hostname", re.compile(r"[a-z0-9-]+\.(?:lan|ts\.net)\b", re.I)),
    ("api_key_pattern", re.compile(r"sk-[a-zA-Z0-9_-]{20,}|ghp_[a-zA-Z0-9]{20,}")),
]


def load_extra_blocklist(path: Path | None = None) -> list[tuple[str, re.Pattern[str]]]:
    env_path = os.environ.get("SESSION_LAKE_PUBLISH_BLOCKLIST")
    candidate = path or (Path(env_path) if env_path is not None else DEFAULT_BLOCKLIST_PATH)
    try:
        candidate.lstat()
    except FileNotFoundError:
        if path is None and env_path is None:
            return []
        raise
    if not candidate.is_file():
        raise ValueError("invalid blocklist")
    extra: list[tuple[str, re.Pattern[str]]] = []
    for raw in candidate.read_text(encoding="utf-8").splitlines():
        term = raw.strip()
        if not term or term.startswith("#"):
            continue
        extra.append(("site_blocklist", re.compile(re.escape(term), re.I)))
    if not extra:
        raise ValueError("empty blocklist")
    return extra


def scan(root: Path, blocklist: Path | None, *, checkout: bool = False) -> dict:
    scanned: list[str] = []
    errors: list[str] = []
    hits: list[dict] = []

    def inspect(name: str, lineno: int, text: str) -> None:
        for label, pattern in patterns:
            if pattern.search(text):
                hits.append({"path": name, "line": lineno, "rule": label})

    def visit(directory: Path) -> None:
        for path in sorted(directory.iterdir()):
            name = path.relative_to(root).as_posix()
            if checkout and name == ".git":
                continue
            inspect(name, 0, name)
            try:
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    visit(path)
                elif stat.S_ISREG(mode):
                    if name == LOGO:
                        if hashlib.sha256(path.read_bytes()).hexdigest() != LOGO_SHA256:
                            errors.append(f"unrecognized artwork: {name}")
                        else:
                            scanned.append(name)
                        continue
                    text = path.read_text(encoding="utf-8")
                    if "\x00" in text:
                        errors.append(f"binary file: {name}")
                        continue
                    for number, line in enumerate(text.splitlines(), 1):
                        inspect(name, number, line)
                    scanned.append(name)
                else:
                    errors.append(f"unsupported entry: {name}")
            except (OSError, UnicodeError):
                errors.append(f"unreadable entry: {name}")

    try:
        extra = load_extra_blocklist(blocklist)
    except (OSError, ValueError):
        extra = []
        errors.append("missing, empty or unreadable blocklist")
    patterns = FORBIDDEN_PATTERNS + extra
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            errors.append("scan root must be a directory")
        else:
            visit(root)
    except OSError:
        errors.append("missing or unreadable scan root")
    missing = sorted(MUST_SCAN.difference(scanned))
    return {"scanned": sorted(scanned), "missing": missing, "errors": errors,
            "hits": hits, "blocklist_terms": len(extra), "ok": not (errors or hits or missing)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="scan every export entry, including .git; omit for a source checkout")
    parser.add_argument("--blocklist", type=Path, help="require this private literal list")
    parser.add_argument("--json", action="store_true", help="include every scanned path")
    args = parser.parse_args()
    report = scan(args.root or REPO_ROOT, args.blocklist, checkout=args.root is None)
    if args.json:
        print(json.dumps(report))
    else:
        for error in report["errors"]:
            print(f"FAIL: {error}")
        for path in report["missing"]:
            print(f"FAIL: required file missing or unscanned: {path}")
        for hit in report["hits"]:
            print("FAIL: {path}:{line} [{rule}]".format(**hit))
        status = "PASS" if report["ok"] else "FAIL"
        print(f"{status}: {len(report['hits'])} privacy/path hits across "
              f"{len(report['scanned'])} scanned files.")
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
