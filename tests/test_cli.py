# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Exercise compile, run, and aggregate with clearly synthetic temporary input."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import Fixture

from oracleaudit.cli import main
from oracleaudit.storage import read_json


def compile_args(fixture: Fixture, output: Path) -> list[str]:
    return [
        "compile",
        "--data",
        str(fixture.data),
        "--binding",
        str(fixture.binding_path),
        "--matrix",
        str(fixture.matrix),
        "--engine",
        "matrix-replay",
        "--output",
        str(output),
        "--seeds",
        "11",
        "--budget",
        "9",
        "--portfolio-size",
        "2",
        "--max-episode-calls",
        "3",
        "--posterior-samples",
        "8",
        "--fantasy-samples",
        "2",
        "--query-shortlist",
        "2",
    ]


def test_cli_end_to_end_with_complete_aggregation(fixture: Fixture, tmp_path: Path) -> None:
    index_dir, runs = tmp_path / "manifests", tmp_path / "runs"
    assert main(compile_args(fixture, index_dir)) == 0
    index = index_dir / "index.json"
    assert (
        main(
            [
                "aggregate",
                "--index",
                str(index),
                "--runs",
                str(runs),
                "--output",
                str(tmp_path / "premature.json"),
            ]
        )
        == 1
    )
    assert not (tmp_path / "premature.json").exists()
    for row in range(4):
        assert (
            main(
                [
                    "run",
                    "--index",
                    str(index),
                    "--row",
                    str(row),
                    "--data",
                    str(fixture.data),
                    "--binding",
                    str(fixture.binding_path),
                    "--matrix",
                    str(fixture.matrix),
                    "--output",
                    str(runs),
                ]
            )
            == 0
        )
    result = tmp_path / "aggregate.json"
    assert (
        main(["aggregate", "--index", str(index), "--runs", str(runs), "--output", str(result)])
        == 0
    )
    value = read_json(result)
    assert value["evidence_kind"] == "synthetic-matrix-replay"
    assert len(value["coverage_by_method"]) == 4
    assert value["run_type"] == "pilot"


def test_cli_detects_changed_bound_input_before_runtime(fixture: Fixture, tmp_path: Path) -> None:
    output = tmp_path / "manifests"
    assert main(compile_args(fixture, output)) == 0
    fixture.data.write_text("{}", encoding="utf-8")
    runs = tmp_path / "runs"
    assert (
        main(
            [
                "run",
                "--index",
                str(output / "index.json"),
                "--row",
                "0",
                "--data",
                str(fixture.data),
                "--binding",
                str(fixture.binding_path),
                "--matrix",
                str(fixture.matrix),
                "--output",
                str(runs),
            ]
        )
        == 1
    )
    assert not runs.exists()


def test_os_errors_report_their_symbolic_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import errno

    import oracleaudit.audit

    private = str(tmp_path / "private-location")

    def quota_exceeded(run: Path) -> None:
        raise OSError(errno.EDQUOT, "Disk quota exceeded", private)

    monkeypatch.setattr(oracleaudit.audit, "audit_ceilings", quota_exceeded)
    code = main(["audit-ceilings", "--run", str(tmp_path), "--output", str(tmp_path / "a.json")])
    err = capsys.readouterr().err
    assert code == 1
    assert "ORACLEAUDIT stopped: OSError (EDQUOT)." in err
    assert private not in err
