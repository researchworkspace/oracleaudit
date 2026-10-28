# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Check the source archive's file inventory using only the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

IGNORED = {
    ".git",
    ".venv",
    "out",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}


def verify(root: Path) -> int:
    """Verify every inventoried file and reject missing, altered or extra source files."""
    manifest = json.loads((root / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "oracleaudit.release.v1":
        raise ValueError("Unknown release manifest schema")
    files = manifest["files"]
    for name, record in files.items():
        entry = PurePosixPath(name)
        if entry.is_absolute() or ".." in entry.parts or "\\" in name:
            raise ValueError("Unsafe manifest path")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked release file: {name}")
        data = path.read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Release file changed: {name}")
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in IGNORED or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Linked release file: {relative.as_posix()}")
        if (
            path.is_file()
            and relative.as_posix() not in files
            and path.name != "RELEASE_MANIFEST.json"
        ):
            raise ValueError(f"Unlisted release file: {relative.as_posix()}")
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    count = verify(args.root)
    print(f"Verified {count} release files.")


if __name__ == "__main__":
    main()
