# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Canonical hashing and atomic experiment checkpoint publication."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical(value: Any) -> bytes:
    """Encode finite JSON deterministically for configuration binding."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    """Return a SHA-256 hash of canonical JSON."""
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path: Path) -> str:
    """Hash exact input bytes, including private releases without publishing them."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    """Reject nonfinite JSON constants rather than treating them as measurements."""

    def reject_constant(value: str) -> Any:
        raise ValueError("Nonfinite JSON is not permitted")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def write_json(path: Path, value: Any) -> None:
    """Atomically create an immutable JSON file; never replace existing evidence."""
    data = canonical(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_json(path: Path, value: Any) -> None:
    """Reuse an identical immutable artifact, rejecting configuration changes."""
    if path.exists():
        if canonical(read_json(path)) != canonical(value):
            raise ValueError("Existing immutable artifact differs from requested configuration")
    else:
        write_json(path, value)
