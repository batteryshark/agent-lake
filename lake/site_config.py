#!/usr/bin/env python3
"""Optional site configuration: where this machine keeps things and what its hosts are called.

Nothing here is required. Without a config file every tool uses generic defaults. A config
file that is unreadable, misspelled or contradictory stops the tool instead of being ignored,
because falling back to defaults could write to the wrong lake or ingest an excluded folder.

    python3 -B -m lake.site_config                 # show the resolved settings
    python3 -B -m lake.site_config --lake-db PATH  # also check an existing lake against them (read-only)

See config.example.toml for every key and docs/migration.md for moving an existing lake.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import tomllib
from typing import Any
import unicodedata

CONFIG_ENV = 'SESSION_LAKE_CONFIG'
APP_DIR = 'session-lake'

# Credential stores and cloud-synced document folders. Site folders are added to these.
DEFAULT_EXCLUDED_FOLDERS = frozenset({
    '.ssh', '.gnupg', 'icloud drive', 'iclouddrive', 'mobile documents', 'com~apple~clouddocs',
})
# A project is the folder after the first of these found in a path, tried in this order.
DEFAULT_PROJECT_ANCHORS = ('projects', 'work', 'worktrees')

INGEST_KINDS = frozenset({'tree', 'opencode-db', 'vault-db', 'orchestra-db'})
INGEST_STAGES = ('misc', 'vaults', 'extras')
_HOST_RE = re.compile(r'[a-z0-9_][a-z0-9_.-]*')  # the form citations can carry


class ConfigError(SystemExit):
    """A bad config file. Most tools resolve defaults at import, so this exits with a plain message."""


@dataclass(frozen=True)
class IngestSource:
    stage: str
    kind: str
    host: str
    key: str
    origin: str
    snapshot: str | None = None
    path: str | None = None
    include: tuple[str, ...] = ()
    harness: str = 'all'


@dataclass(frozen=True)
class SiteConfig:
    file: Path | None = None
    sections: frozenset[str] = frozenset()
    values: dict[str, Any] = field(default_factory=dict)       # top-level scalar keys
    local_host: str | None = None
    aliases: dict[str, str] = field(default_factory=dict)
    peers: dict[str, str] = field(default_factory=dict)
    distinct_hosts: frozenset[str] = frozenset()
    excluded_folders: frozenset[str] = DEFAULT_EXCLUDED_FOLDERS
    project_anchors: tuple[str, ...] = DEFAULT_PROJECT_ANCHORS
    acap: dict[str, Path] = field(default_factory=dict)
    backup_remote: str | None = None
    backup_status_file: Path | None = None
    ingest: dict[str, Any] = field(default_factory=dict)
    ingest_sources: tuple[IngestSource, ...] = ()
    extract: dict[str, str] = field(default_factory=dict)


# --- Locations --------------------------------------------------------------

def app_dir(xdg_env: str, home_default: str) -> Path:
    """The XDG directory if set, except that an existing directory under HOME keeps being used."""
    legacy = Path.home() / home_default / APP_DIR
    base = os.environ.get(xdg_env, '')
    if not os.path.isabs(base):  # the XDG specification says to ignore relative values
        return legacy
    chosen = Path(base) / APP_DIR
    return legacy if legacy.is_dir() and not chosen.exists() else chosen


def config_path() -> tuple[Path, bool]:
    """Return (path, required). A file named by the environment must exist."""
    explicit = os.environ.get(CONFIG_ENV)
    if explicit:
        return Path(os.path.expanduser(explicit)).absolute(), True
    return app_dir('XDG_CONFIG_HOME', '.config') / 'config.toml', False


# --- Validation -------------------------------------------------------------

def folder_name(value: str) -> str:
    return unicodedata.normalize('NFKC', value).casefold().strip()


class _Reader:
    """Typed access to one TOML table that reports the offending key and rejects unknown ones."""

    def __init__(self, where: Path, name: str, table: Any, allowed: Iterable[str]):
        self.where, self.name = where, name
        if not isinstance(table, dict):
            self.fail(None, 'must be a table')
        self.table = table
        for key in table:
            if key not in set(allowed):
                self.fail(key, f'is not a known setting (expected one of: {", ".join(sorted(allowed))})')

    def fail(self, key: str | None, why: str) -> None:
        label = '.'.join(x for x in (self.name, key) if x)
        raise ConfigError(f'session-lake config {self.where}: {label or "file"} {why}')

    def text(self, key: str) -> str | None:
        value = self.table.get(key)
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            self.fail(key, 'must be a non-empty string')
        return value.strip()

    def path(self, key: str) -> Path | None:
        value = self.text(key)
        if value is None:
            return None
        path = Path(os.path.expandvars(os.path.expanduser(value)))
        if not path.is_absolute():
            self.fail(key, f'must be an absolute path (got {value!r})')
        return path

    def flag(self, key: str) -> bool:
        value = self.table.get(key, False)
        if not isinstance(value, bool):
            self.fail(key, 'must be true or false')
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        value = self.table.get(key, [])
        if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
            self.fail(key, 'must be a list of non-empty strings')
        return tuple(value)

    def folders(self, key: str) -> tuple[str, ...]:
        names = tuple(folder_name(x) for x in self.texts(key))
        for name in names:
            if '/' in name or '\\' in name:
                # It would never match, so the folder would be ingested.
                self.fail(key, f'takes folder names, not paths (got {name!r})')
        return names

    def host(self, key: str, value: Any = None) -> str | None:
        value = self.table.get(key) if value is None else value
        if value is None:
            return None
        name = value.strip().lower() if isinstance(value, str) else ''
        if not _HOST_RE.fullmatch(name):
            self.fail(key, 'must be a host name of letters, digits, ".", "_" or "-"')
        return name


def parse(raw: dict[str, Any], where: Path) -> SiteConfig:
    scalar_keys = ('lake_db', 'fts_db', 'raw_lake_db', 'llama_swap_url')
    sections = ('hosts', 'exclude', 'projects', 'acap', 'backup', 'ingest', 'extract')
    top = _Reader(where, '', raw, (*scalar_keys, *sections))
    values: dict[str, Any] = {k: top.path(k) for k in scalar_keys[:3]}
    values['llama_swap_url'] = top.text('llama_swap_url')

    def section(name: str, *allowed: str) -> _Reader:
        return _Reader(where, name, raw.get(name, {}), allowed)

    hosts = section('hosts', 'local', 'aliases', 'peers', 'distinct')

    def host_map(name: str) -> dict[str, str]:
        table = hosts.table.get(name, {})
        reader = _Reader(where, f'hosts.{name}', table, table if isinstance(table, dict) else ())
        out: dict[str, str] = {}
        for key, value in table.items():
            alias = key.strip().lower() if name == 'aliases' else key
            if not alias or out.setdefault(alias, reader.host(key, value or '')) != reader.host(key, value or ''):
                reader.fail(key, 'is empty or listed twice with different names')
        return out

    aliases, peers = host_map('aliases'), host_map('peers')
    local = hosts.host('local')
    distinct = frozenset(hosts.host('distinct', x) for x in hosts.texts('distinct'))
    for name in {*aliases.values(), *peers.values(), *distinct, *([local] if local else [])}:
        if aliases.get(name, name) != name:
            hosts.fail('aliases', f'renames {name!r}, which is itself used as a final host name')

    projects = section('projects', 'anchors')
    anchors = projects.folders('anchors')
    if 'anchors' in projects.table and not anchors:
        projects.fail('anchors', 'must not be empty')

    acap = section('acap', 'archive', 'received')
    backup = section('backup', 'remote', 'status_file')
    remote = backup.text('remote')
    if remote is not None:
        try:
            check_remote(remote)
        except ValueError as exc:
            backup.fail('remote', str(exc))

    ingest = section('ingest', 'restic_bin', 'restic_repo', 'restic_password_file', 'restic_other_user', 'live_tag', 'sources')
    extract = section('extract', 'draft_model', 'audit_model')
    return SiteConfig(
        file=where,
        sections=frozenset(k for k in sections if k in raw),
        values={k: v for k, v in values.items() if v is not None},
        local_host=local, aliases=aliases, peers=peers, distinct_hosts=distinct,
        excluded_folders=DEFAULT_EXCLUDED_FOLDERS.union(section('exclude', 'folders').folders('folders')),
        project_anchors=anchors or DEFAULT_PROJECT_ANCHORS,
        acap={k: p for k in ('archive', 'received') if (p := acap.path(k))},
        backup_remote=remote, backup_status_file=backup.path('status_file'),
        ingest={
            **{k: ingest.text(k) for k in ('restic_bin', 'restic_repo', 'restic_password_file', 'live_tag')},
            'restic_other_user': ingest.flag('restic_other_user'),
        },
        ingest_sources=_ingest_sources(where, ingest),
        extract={k: v for k in ('draft_model', 'audit_model') if (v := extract.text(k))},
    )


def _ingest_sources(where: Path, ingest: _Reader) -> tuple[IngestSource, ...]:
    tables = ingest.table.get('sources', [])
    if not isinstance(tables, list):
        ingest.fail('sources', 'must be written as [[ingest.sources]] tables')
    out: list[IngestSource] = []
    for number, table in enumerate(tables, 1):
        r = _Reader(where, f'ingest.sources #{number}', table,
                    ('stage', 'kind', 'host', 'key', 'origin', 'snapshot', 'path', 'include', 'harness'))
        stage, kind, host = r.text('stage'), r.text('kind'), r.host('host')
        if stage not in INGEST_STAGES:
            r.fail('stage', f'must be one of: {", ".join(INGEST_STAGES)}')
        if kind not in INGEST_KINDS:
            r.fail('kind', f'must be one of: {", ".join(sorted(INGEST_KINDS))}')
        if host is None:
            r.fail('host', 'is required')
        snapshot, path = r.text('snapshot'), r.text('path')
        if kind == 'tree' and not (snapshot and r.texts('include')):
            r.fail(None, 'of kind "tree" needs snapshot and include')
        if kind != 'tree' and not path:
            r.fail('path', f'is required for kind {kind!r}')
        if not snapshot and path and not os.path.isabs(path):
            r.fail('path', 'must be absolute')
        out.append(IngestSource(
            stage=stage, kind=kind, host=host, snapshot=snapshot, path=path, include=r.texts('include'),
            key=r.text('key') or f'{stage}:{snapshot or path}',
            origin=r.text('origin') or ('restic' if snapshot else 'local-file'),
            harness=r.text('harness') or 'all',
        ))
    keys = [s.key for s in out]
    if len(set(keys)) != len(keys):
        ingest.fail('sources', 'use the same key twice, so one of them would never run')
    return tuple(out)


def check_remote(remote: str) -> str:
    """Accept an rclone directory of our own; refuse the root of a remote or disk."""
    name, colon, tail = remote.partition(':')
    if not colon and os.path.isabs(remote):
        tail = remote
    elif not colon or not re.fullmatch(r'[\w.+@ -]+', name) or name.startswith('-'):
        raise ValueError(f'must look like "remote:folder" or an absolute path (got {remote!r})')
    parts = [p for p in tail.split('/') if p not in ('', '.')]
    if not parts or '..' in parts:
        raise ValueError(f'must name a dedicated folder, not a root or parent (got {remote!r})')
    return remote.rstrip('/')


# --- Loading ----------------------------------------------------------------

@lru_cache(maxsize=None)
def load(path: Path, required: bool = False) -> SiteConfig:
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        if required or path.is_symlink():
            raise ConfigError(f'session-lake config not found: {path}') from None
        return SiteConfig()
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f'session-lake config {path} cannot be read: {exc}') from None
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f'session-lake config {path} is not valid TOML: {exc}') from None
    return parse(raw, path)


@lru_cache(maxsize=None)
def _for_environment(*_environment: str | None) -> SiteConfig:
    return load(*config_path())


def site() -> SiteConfig:
    """The active configuration, re-resolved only when the environment that selects it changes."""
    return _for_environment(*map(os.environ.get, (CONFIG_ENV, 'XDG_CONFIG_HOME', 'HOME')))


# --- Hosts and ACap archives ------------------------------------------------

def canonical_host(host: str | None) -> str:
    key = (host or '').strip().lower()
    return site().aliases.get(key, key) or 'unknown'


def local_host() -> str:
    return site().local_host or canonical_host(socket.gethostname())


@dataclass(frozen=True)
class AcapArchive:
    path: Path
    host: str
    label: str    # unique file name stem for backups


def received_root(home: Path | None = None) -> Path:
    return site().acap.get('received') or (home or Path.home()) / '.local' / 'share' / 'acap-received'


def acap_archives(home: Path | None = None) -> list[AcapArchive]:
    """The local ACap archive, then those received from peers. A configured location must exist."""
    cfg = site()
    for key, path in cfg.acap.items():
        if not (path.is_file() if key == 'archive' else path.is_dir()):
            raise FileNotFoundError(f'ACap {key} set in {cfg.file} not found: {path}')
    out = []
    local = cfg.acap.get('archive') or (home or Path.home()) / '.local' / 'share' / 'acap' / 'archive.sqlite'
    if local.is_file():
        out.append(AcapArchive(local, local_host(), local_host()))
    root = received_root(home)
    if root.is_dir():
        for peer in sorted(p for p in root.iterdir() if p.is_dir()):
            name = cfg.peers.get(peer.name, peer.name)
            # Peers may keep one archive per replica in a subdirectory.
            for n, path in enumerate(sorted(peer.rglob('archive.sqlite'))):
                out.append(AcapArchive(path, canonical_host(name), f'{name}-{n}' if n else name))
    return out


# --- Agreement between a lake and the configuration --------------------------

POLICY_KEY = 'site_policy'    # in compaction_meta


def current_policy() -> dict[str, Any]:
    cfg = site()
    return {
        'local_host': local_host(),
        'aliases': dict(sorted(cfg.aliases.items())),
        'peers': dict(sorted(cfg.peers.items())),
        'excluded_folders': sorted(cfg.excluded_folders),
        'project_anchors': list(cfg.project_anchors),
    }


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def lake_hosts(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute('SELECT host FROM sessions UNION SELECT host FROM harness_artifacts')}


def policy_problems(conn: sqlite3.Connection, *, accept: bool = False) -> list[str]:
    """Reasons why writing to this lake now would split identities or loosen its exclusions.

    `accept` acknowledges a changed policy. It never excuses hosts that still need renaming.
    """
    hosts = lake_hosts(conn)
    if not hosts:
        return []
    problems = [
        f'the lake holds host {h!r}, now called {canonical_host(h)!r}: run python3 -B -m lake.archive.canonicalize_hosts first'
        for h in sorted(hosts) if canonical_host(h) != h
    ]
    if accept:
        return problems
    row = None
    if 'compaction_meta' in _tables(conn):
        row = conn.execute('SELECT value FROM compaction_meta WHERE key = ?', (POLICY_KEY,)).fetchone()
    cfg, now = site(), current_policy()
    if row is None:
        missing = sorted({'hosts', 'exclude'} - cfg.sections)
        if missing:
            problems.append(
                'it was built before site settings were recorded, and the config has no '
                + ' or '.join(f'[{m}]' for m in missing) + ' section')
        return problems
    old = json.loads(row[0])

    def renamed(before: str, after: str) -> bool:
        return before != after and before in hosts and not {before, after} <= cfg.distinct_hosts

    if renamed(old['local_host'], now['local_host']):
        problems.append(f'this machine was {old["local_host"]!r} and is now {now["local_host"]!r}')
    for alias, before in old['aliases'].items():
        if renamed(before, canonical_host(alias)):
            problems.append(f'host {alias!r} was filed under {before!r} and is now {canonical_host(alias)!r}')
    for peer, before in old['peers'].items():
        if renamed(before, now['peers'].get(peer, peer)):
            problems.append(f'peer {peer!r} was filed under {before!r} and is now {now["peers"].get(peer, peer)!r}')
    dropped = sorted(set(old['excluded_folders']) - set(now['excluded_folders']))
    if dropped:
        problems.append(f'these folders are no longer excluded: {", ".join(dropped)}')
    if old['project_anchors'] != now['project_anchors']:
        problems.append('the project folder anchors changed, so projects and pins would be named differently')
    return problems


def require_policy(conn: sqlite3.Connection, *, accept: bool = False) -> None:
    problems = policy_problems(conn, accept=accept)
    if problems:
        raise ValueError(
            'site settings do not match this lake; nothing was written:\n  - ' + '\n  - '.join(problems)
            + f'\nConfig: {site().file or "none (looked for " + str(config_path()[0]) + ")"}. See docs/migration.md.')


def record_policy(conn: sqlite3.Connection) -> None:
    conn.execute('CREATE TABLE IF NOT EXISTS compaction_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    value = json.dumps(current_policy(), sort_keys=True)
    old = conn.execute('SELECT value FROM compaction_meta WHERE key = ?', (POLICY_KEY,)).fetchone()
    if old != (value,):
        conn.execute('INSERT OR REPLACE INTO compaction_meta VALUES (?, ?)', (POLICY_KEY, value))


# --- CLI --------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Show the resolved site settings; optionally check a lake against them.')
    ap.add_argument('--lake-db', type=Path, help='Existing lake to check, opened read-only')
    args = ap.parse_args(argv)
    from lake import paths  # imports this module

    cfg = site()
    print(json.dumps({
        'config': str(cfg.file) if cfg.file else None,
        'lake_db': str(paths.default_lake_db()),
        'fts_db': str(paths.default_fts_db()),
        'raw_lake_db': str(paths.default_raw_lake_db()),
        **current_policy(),
        'distinct_hosts': sorted(cfg.distinct_hosts),
        'backup_remote': cfg.backup_remote,
        'ingest_sources': len(cfg.ingest_sources),
    }, indent=2))
    if args.lake_db is None:
        return 0
    try:
        with closing(sqlite3.connect(args.lake_db.expanduser().absolute().as_uri() + '?mode=ro', uri=True)) as conn:
            require_policy(conn)
    except (ValueError, sqlite3.Error) as exc:
        print(f'site_config: {exc}', file=sys.stderr)
        return 2
    print('Lake and settings agree.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
