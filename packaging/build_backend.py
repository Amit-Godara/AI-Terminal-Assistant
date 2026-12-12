"""Reproducible build & checksum manifest generator for standalone backend binaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = Path(__file__).resolve().parent / "ai_terminal_backend.spec"
DIST_DIR = PROJECT_ROOT / "dist-backend"
BUILD_DIR = PROJECT_ROOT / "build-backend"

VERSION = "2.0.0"


def detect_target_id() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "windows":
        plat = "win32"
    elif sys_name == "darwin":
        plat = "darwin"
    else:
        plat = "linux"

    if machine in ("amd64", "x86_64", "x64"):
        arch = "x64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine
    return f"{plat}-{arch}"


def artifact_filename(target_id: str) -> str:
    ext = ".exe" if target_id.startswith("win32-") else ""
    return f"ai-terminal-backend-{target_id}{ext}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_backend(clean: bool = True) -> Dict[str, object]:
    target_id = detect_target_id()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        f"--distpath={DIST_DIR}",
        f"--workpath={BUILD_DIR}",
    ]
    if clean:
        cmd.append("--clean")
    cmd.append(str(SPEC_PATH))

    print(f"Building standalone backend for {target_id}...")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    raw_name = "ai-terminal-backend.exe" if target_id.startswith("win32-") else "ai-terminal-backend"
    raw_artifact = DIST_DIR / raw_name
    if not raw_artifact.exists():
        raise FileNotFoundError(f"Expected PyInstaller output not found: {raw_artifact}")

    final_name = artifact_filename(target_id)
    final_path = DIST_DIR / final_name
    if final_path.exists():
        final_path.unlink()
    shutil.move(str(raw_artifact), str(final_path))

    checksum = sha256_file(final_path)
    manifest = {
        "version": VERSION,
        "target": target_id,
        "filename": final_name,
        "sha256": checksum,
        "size_bytes": final_path.stat().st_size,
    }
    manifest_path = DIST_DIR / f"{final_name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built: {final_path}")
    print(f"SHA-256: {checksum}")
    print(f"Manifest: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone AI Terminal Assistant backend binary.")
    parser.add_argument("--no-clean", action="store_true", help="Skip PyInstaller --clean")
    args = parser.parse_args()
    build_backend(clean=not args.no_clean)


if __name__ == "__main__":
    main()
