"""Shared runtime path & config resolution for session-lake (zero hardcoded user paths).

Resolution priority (highest first):
  1. Explicit CLI flag (--lake-db / --fts-db / --llama-swap-url)
  2. Environment variable (SESSION_LAKE_DB / SESSION_LAKE_FTS_DB / LLAMA_SWAP_URL / ...)
  3. Optional private site config (SESSION_LAKE_CONFIG, else ~/.config/session-lake/config.toml)
  4. Generic defaults (~/.local/share/session-lake/...)

XDG_CONFIG_HOME and XDG_DATA_HOME are honoured unless the directory under HOME already exists
and the XDG one does not. A config file that cannot be used is an error; see site_config.py.
"""
from __future__ import annotations

import os
from pathlib import Path

from lake.site_config import app_dir, site

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL_PATH = REPO_ROOT / 'lake/archive/schema.sql'


def _resolve_path(env_key: str, cfg_key: str, filename: str) -> Path:
    val = os.environ.get(env_key)
    if val:
        return Path(os.path.expandvars(os.path.expanduser(val))).absolute()
    return site().values.get(cfg_key) or app_dir('XDG_DATA_HOME', '.local/share') / filename


def default_lake_db() -> Path:
    return _resolve_path('SESSION_LAKE_DB', 'lake_db', 'session-lake.sqlite')


def default_fts_db() -> Path:
    return _resolve_path('SESSION_LAKE_FTS_DB', 'fts_db', 'session-lake-fts.sqlite')


def default_raw_lake_db() -> Path:
    return _resolve_path('SESSION_LAKE_RAW_DB', 'raw_lake_db', 'session-lake-raw.sqlite')


def default_llama_swap_url() -> str:
    return os.environ.get('LLAMA_SWAP_URL') or site().values.get('llama_swap_url', 'http://127.0.0.1:8780')
