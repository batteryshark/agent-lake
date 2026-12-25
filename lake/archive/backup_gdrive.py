#!/usr/bin/env python3
"""Safely snapshot and back up session-lake.sqlite + ACap archives to an rclone remote.

There is no default destination: set `remote` under [backup] in the site config, or pass
--remote. Files are only ever written below that folder; nothing on the remote is deleted.
Uses SQLite's online backup API so WAL-mode databases are always backed up consistently,
compresses with multi-threaded zstd, and uploads via rclone copyto.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from lake.paths import default_lake_db
from lake.site_config import acap_archives, check_remote, site


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def sqlite_snapshot_and_zstd(src_db: Path, out_zst: Path, *, lake: bool = False) -> tuple[dict, dict[str, int]]:
    """Return compressed file metadata and, for the lake, row counts from the same snapshot."""
    t0 = time.time()
    tmp_db = out_zst.with_suffix('')  # strips .zst
    if tmp_db.exists():
        tmp_db.unlink()
    if out_zst.exists():
        out_zst.unlink()

    print(f'[snapshot] Backing up {src_db} ({src_db.stat().st_size / 1e9:.2f} GB)...', flush=True)
    counts = {}
    with closing(sqlite3.connect(tmp_db)) as snapshot:
        with closing(sqlite3.connect(src_db.as_uri() + '?mode=ro', uri=True, timeout=60.0)) as source:
            source.backup(snapshot, pages=2000)
        # A concurrent sync can change the source at any point, even between two counts.
        if lake:
            for table in ('sessions', 'turns', 'tool_invocations', 'harness_artifacts'):
                counts[table] = snapshot.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]

    uncompressed_bytes = tmp_db.stat().st_size
    t_snap = time.time() - t0
    print(f'[zstd] Compressing {tmp_db.name} ({uncompressed_bytes / 1e9:.2f} GB, snapshot took {t_snap:.1f}s)...', flush=True)

    t1 = time.time()
    subprocess.run(
        ['zstd', '-T0', '-3', '-f', '--rm', str(tmp_db), '-o', str(out_zst)],
        check=True,
    )
    compressed_bytes = out_zst.stat().st_size
    digest = sha256_file(out_zst)
    print(
        f'[zstd] {out_zst.name}: {compressed_bytes / 1e9:.2f} GB '
        f'({compressed_bytes / max(uncompressed_bytes, 1) * 100:.1f}%) in {time.time() - t1:.1f}s',
        flush=True,
    )
    return {
        'source': str(src_db),
        'uncompressed_bytes': uncompressed_bytes,
        'compressed_bytes': compressed_bytes,
        'zst_sha256': digest,
    }, counts


def upload_file(local_path: Path, remote_path: str) -> None:
    t0 = time.time()
    print(f'[upload] {local_path.name} -> {remote_path}...', flush=True)
    subprocess.run(
        ['rclone', 'copyto', '--drive-chunk-size', '64M', str(local_path), remote_path],
        check=True,
    )
    print(f'[upload] Done in {time.time() - t0:.1f}s', flush=True)


def backup(lake_db: Path, remote: str, acap_targets: list[tuple[str, Path]], status_file: Path | None) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix='.backup-tmp-', dir=lake_db.parent))
    try:
        lake_zst = tmp_dir / 'session-lake.sqlite.zst'
        lake_info, counts = sqlite_snapshot_and_zstd(lake_db, lake_zst, lake=True)
        manifest = {
            'backed_up_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'),
            'remote_root': remote,
            'lake_counts': counts,
            'files': {'session-lake.sqlite.zst': lake_info},
        }

        # 1. session-lake.sqlite
        upload_file(lake_zst, f'{remote}/session-lake.sqlite.zst')
        lake_zst.unlink(missing_ok=True)

        # 2. Local ACap archive and those received from peers
        for label, db_p in acap_targets:
            zst_name = f'{label}.archive.sqlite.zst'
            zst_path = tmp_dir / zst_name
            info, _ = sqlite_snapshot_and_zstd(db_p, zst_path)
            manifest['files'][f'acap/{zst_name}'] = info
            upload_file(zst_path, f'{remote}/acap/{zst_name}')
            zst_path.unlink(missing_ok=True)

        # 3. Optional status file, then manifest.json last
        if status_file:
            upload_file(status_file, f'{remote}/STATUS.md')

        manifest_path = tmp_dir / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        upload_file(manifest_path, f'{remote}/manifest.json')
        print(f'\n[backup] Uploaded {len(manifest["files"])} database(s) and the manifest to {remote}/', flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    cfg = site()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lake-db', type=Path, default=default_lake_db(), help='Lake to back up (default: %(default)s)')
    ap.add_argument('--remote', default=cfg.backup_remote, help='rclone folder, e.g. mydrive:session-lake (default: site config)')
    ap.add_argument('--dry-run', action='store_true', help='List what would be uploaded and stop')
    args = ap.parse_args(argv)
    lake_db = args.lake_db.expanduser().absolute()
    try:
        if not args.remote:
            raise ValueError('no destination: set remote under [backup] in the site config, or pass --remote')
        remote = check_remote(args.remote)
        if not lake_db.is_file():
            raise FileNotFoundError(f'Session lake DB not found at {lake_db}')
        acap_targets = [(a.label, a.path) for a in acap_archives()]
        labels = [label.lower() for label, _ in acap_targets]
        clashes = sorted({x for x in labels if labels.count(x) > 1})
        if clashes:
            raise ValueError(f'several ACap archives would overwrite each other as: {", ".join(clashes)}. '
                             'Give each peer its own name under [hosts.peers].')
        status_file = cfg.backup_status_file
        if status_file and not status_file.is_file():
            raise FileNotFoundError(f'backup.status_file not found: {status_file}')
        if args.dry_run:
            print(f'{lake_db} -> {remote}/session-lake.sqlite.zst')
            for label, path in acap_targets:
                print(f'{path} -> {remote}/acap/{label}.archive.sqlite.zst')
            if status_file:
                print(f'{status_file} -> {remote}/STATUS.md')
            return 0
        for tool in ('zstd', 'rclone'):
            if not shutil.which(tool):
                raise FileNotFoundError(f'{tool} is not installed')
        backup(lake_db, remote, acap_targets, status_file)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        print(f'backup_gdrive: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
