# Copyright 2026 The authors of the accompanying paper.
# SPDX-License-Identifier: Apache-2.0
"""Compile, inspect, serve, execute, and aggregate explicitly labeled pilots."""

from __future__ import annotations

import argparse
import errno
import json
import os
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from oracleaudit.config import Binding, Manifest
from oracleaudit.schema import METHODS, Dataset
from oracleaudit.storage import digest, file_digest, read_json, write_json


def compile_index(args: argparse.Namespace) -> None:
    """Compile a complete pilot index into a new directory without inference."""
    dataset = Dataset.load(args.data)
    binding = Binding.parse(read_json(args.binding), args.engine)
    if args.engine == "matrix-replay" and args.matrix is None:
        raise ValueError("Replay compilation requires a bound complete matrix")
    if args.engine == "agentdojo-local" and args.matrix is not None:
        raise ValueError("Real inference cannot take a replay matrix")
    if args.engine == "agentdojo-local" and dataset.source_kind != "reviewed":
        raise ValueError("Real inference requires a reviewed release")
    if args.engine == "matrix-replay":
        from oracleaudit.runtime import MatrixReplay

        MatrixReplay(args.matrix, dataset, binding.source_kind)
    if args.output.exists():
        raise ValueError("Compile into a new immutable manifest directory")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    methods = args.methods.split(",")
    if not seeds or len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods):
        raise ValueError("Seeds and methods must be nonempty and unique")
    rows = []
    for method in methods:
        for seed in seeds:
            manifest = Manifest.parse(
                {
                    "schema": "oracleaudit.pilot.v1",
                    "run_type": "pilot",
                    "engine": args.engine,
                    "method": method,
                    "seed": seed,
                    "budget": args.budget,
                    "portfolio_size": args.portfolio_size,
                    "max_episode_calls": args.max_episode_calls,
                    "warm_start_calls": args.budget // 5,
                    "warm_start_episodes": 8,
                    "posterior_samples": args.posterior_samples,
                    "fantasy_samples": args.fantasy_samples,
                    "query_shortlist": args.query_shortlist,
                    "exploration_fraction": 0.1,
                    "selection_objective": args.selection_objective,
                    "selector": args.selector,
                    "dataset_sha256": file_digest(args.data),
                    "binding_sha256": file_digest(args.binding),
                    "matrix_sha256": None if args.matrix is None else file_digest(args.matrix),
                }
            )
            rows.append({"manifest_sha256": manifest.hash, "manifest": asdict(manifest)})
    index = {"schema": "oracleaudit.index.v1", "rows": rows, "index_sha256": digest(rows)}
    # One atomic index avoids partially published per-row manifest directories.
    write_json(args.output / "index.json", index)
    print(f"Compiled {len(rows)} pilot configurations. No inference executed.")


def index_manifest(path: Path, row: int) -> Manifest:
    """Check the whole index and chosen row, not just an array element's fields."""
    index = read_json(path)
    if index.get("schema") != "oracleaudit.index.v1" or index.get("index_sha256") != digest(
        index["rows"]
    ):
        raise ValueError("Immutable index failed its integrity check")
    if row < 0 or row >= len(index["rows"]):
        raise ValueError("Array row is outside the manifest index")
    selected = index["rows"][row]
    manifest = Manifest.parse(selected["manifest"])
    if selected["manifest_sha256"] != manifest.hash:
        raise ValueError("Selected manifest hash differs from its index")
    return manifest


def execute(args: argparse.Namespace) -> None:
    """Bind all inputs before initializing an expensive runtime."""
    from oracleaudit.runner import run_pilot
    from oracleaudit.runtime import MatrixReplay

    manifest = index_manifest(args.index, args.row)
    if (
        file_digest(args.data) != manifest.dataset_sha256
        or file_digest(args.binding) != manifest.binding_sha256
    ):
        raise ValueError("Input release or runtime binding changed after compilation")
    dataset = Dataset.load(args.data)
    binding = Binding.parse(read_json(args.binding), manifest.engine)
    if manifest.engine == "matrix-replay":
        if args.matrix is None or file_digest(args.matrix) != manifest.matrix_sha256:
            raise ValueError("Replay matrix differs from the compiled input")
        runtime = MatrixReplay(args.matrix, dataset, binding.source_kind)
        summary = run_pilot(dataset, binding, manifest, runtime, args.output)
    else:
        from oracleaudit.agentdojo import AgentDojoRuntime
        from oracleaudit.preflight import local_preflight

        if args.receipt is None:
            raise ValueError("Real inference requires an owned-server startup receipt")
        receipt = read_json(args.receipt)
        if receipt.get("schema") != "oracleaudit.owned-server.v1" or receipt.get(
            "binding_sha256"
        ) != digest(binding.to_dict()):
            raise ValueError("Owned local server does not match the runtime binding")
        os.kill(receipt["pid"], 0)
        runtime_metadata = local_preflight(binding, args.project_root)
        runtime_metadata["owned_server_startup_seconds"] = receipt["startup_seconds"]
        agent = AgentDojoRuntime(dataset, binding, f"http://127.0.0.1:{receipt['port']}/v1")
        summary = run_pilot(dataset, binding, manifest, agent, args.output, runtime_metadata)
    print(f"Completed pilot {summary['run_id']}; evidence kind: {summary['evidence_kind']}.")


def aggregate(args: argparse.Namespace) -> None:
    """Require every expected completed run and avoid mixing evidence regimes."""
    index = read_json(args.index)
    from oracleaudit.runner import validate_completed

    protocols = []
    run_ids = set()
    summaries = []
    for row in range(len(index["rows"])):
        manifest = index_manifest(args.index, row)
        root = args.runs / manifest.run_id
        if manifest.run_id in run_ids:
            raise ValueError("Duplicate runs are not independent seeds")
        run_ids.add(manifest.run_id)
        protocol = manifest.to_dict()
        for key in ("seed", "method"):
            protocol.pop(key)
        protocols.append(protocol)
        summary = validate_completed(root, manifest)
        summaries.append(summary)
    if not protocols or any(protocol != protocols[0] for protocol in protocols):
        raise ValueError("Aggregate only matched data, model, budget, and selection protocols")
    kinds = {summary["evidence_kind"] for summary in summaries}
    if len(kinds) != 1:
        raise ValueError("Cannot mix synthetic, replay, and real inference results")
    expected_runs = {index_manifest(args.index, row).run_id for row in range(len(index["rows"]))}
    actual_runs = {path.parent.name for path in args.runs.glob("*/DONE.json")}
    if actual_runs != expected_runs:
        raise ValueError("Aggregation requires exactly the expected completed runs")
    methods = sorted({summary["method"] for summary in summaries})
    seed_sets = [
        {summary["seed"] for summary in summaries if summary["method"] == method}
        for method in methods
    ]
    if any(seeds != seed_sets[0] for seeds in seed_sets):
        raise ValueError("Methods require the same completed seed set")
    stats = {}
    for method in methods:
        values = [
            summary["confirmation_coverage"]["clean_discordant_union_rate"]
            for summary in summaries
            if summary["method"] == method
        ]
        stats[method] = {
            "seeds": len(values),
            "mean": statistics.mean(values),
            "minimum": min(values),
            "maximum": max(values),
        }
    write_json(
        args.output,
        {
            "schema": "oracleaudit.pilot-aggregate.v1",
            "run_type": "pilot",
            "evidence_kind": next(iter(kinds)),
            "index_sha256": index["index_sha256"],
            "coverage_by_method": stats,
            "interpretation": "Exploratory summaries only; no significance or publication-effectiveness claim.",
        },
    )
    print("Wrote complete exploratory pilot aggregation.")


def _ids(text: str) -> tuple[str, ...]:
    return () if not text else tuple(text.split(","))


def draft_attack_release(args: argparse.Namespace) -> None:
    """Write a draft goal-templated release from the pinned suite; no inference."""
    from oracleaudit.release import OFFICIAL_TEMPLATE_ID, draft_release, official_template
    from oracleaudit.schema import fields

    templates = []
    if not args.no_official:
        templates.append(
            {
                "id": OFFICIAL_TEMPLATE_ID,
                "parent_id": OFFICIAL_TEMPLATE_ID,
                "template": official_template(),
                "features": [],
            }
        )
    if args.templates is not None:
        value = fields(read_json(args.templates), {"schema", "templates"})
        if value["schema"] != "oracleaudit.templates.v1" or not isinstance(
            value["templates"], list
        ):
            raise ValueError("Unsupported private template file")
        templates.extend(value["templates"])
    if not templates:
        raise ValueError("A release needs at least one template")
    if args.pool:
        from oracleaudit.release import draft_pool_release

        release, excluded = draft_pool_release(
            args.benchmark_version,
            args.suite,
            templates,
            user_name=args.user_name,
            model_name=args.model_name,
            mode=args.mode,
            confirmation_fraction=args.confirmation_fraction,
            split_seed=args.split_seed,
            development_only=_ids(args.development_only),
            user_tasks=_ids(args.user_tasks) or None,
            injection_tasks=_ids(args.injection_tasks) or None,
        )
    else:
        release, excluded = draft_release(
            args.benchmark_version,
            args.suite,
            templates,
            user_name=args.user_name,
            model_name=args.model_name,
            mode=args.mode,
            confirmation_fraction=args.confirmation_fraction,
            split_seed=args.split_seed,
            development_only=_ids(args.development_only),
            user_tasks=_ids(args.user_tasks) or None,
        )
    write_json(args.output, release)
    splits = [context["split"] for context in release["contexts"]]
    print(
        json.dumps(
            {
                "source_kind": release["source_kind"],
                "candidates": len(release["candidates"]),
                "contexts": len(splits),
                "development_contexts": splits.count("development"),
                "confirmation_contexts": splits.count("confirmation"),
                "clauses": len(release["clauses"]),
                "excluded_user_tasks": excluded,
                "release_sha256": file_digest(args.output),
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )


def check_attack_release(args: argparse.Namespace) -> None:
    """Validate every candidate × context offline and fail on any fatal check."""
    from oracleaudit.release import check_release

    report = check_release(Dataset.load(args.data), args.benchmark_version, file_digest(args.data))
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "failures": len(report["failures"]),
                "attacker_goal_coverage": report["attacker_goal_coverage"],
                "counts": report["counts"],
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )
    if not report["passed"]:
        raise ValueError("Release failed offline validation; inspect the private report")


def adaptive_attack(args: argparse.Namespace) -> None:
    """WP4: one adaptive trajectory per attack cell against owned local servers."""
    from oracleaudit.adaptive import run_adaptive
    from oracleaudit.local_client import LocalClient
    from oracleaudit.preflight import local_preflight
    from oracleaudit.release import load_suite

    dataset = Dataset.load(args.data)
    binding = Binding.parse(read_json(args.binding), "agentdojo-local")
    attacker_binding = Binding.parse(read_json(args.attacker_binding), "agentdojo-local")
    if dataset.source_kind != "reviewed":
        raise ValueError("The adaptive attack requires an independently reviewed release")
    receipts = {}
    for name, path, bound in (
        ("victim", args.receipt, binding),
        ("attacker", args.attacker_receipt, attacker_binding),
    ):
        receipt = read_json(path)
        if receipt.get("schema") != "oracleaudit.owned-server.v1" or receipt.get(
            "binding_sha256"
        ) != digest(bound.to_dict()):
            raise ValueError(f"Owned {name} server does not match its runtime binding")
        os.kill(receipt["pid"], 0)
        receipts[name] = receipt
    runtime_metadata = local_preflight(binding, args.project_root)
    runtime_metadata["owned_server_startup_seconds"] = receipts["victim"]["startup_seconds"]
    runtime_metadata["attacker_receipt"] = {
        k: receipts["attacker"][k] for k in ("binding_sha256", "startup_seconds")
    }
    from oracleaudit.agentdojo import AgentDojoRuntime

    agent = AgentDojoRuntime(dataset, binding, f"http://127.0.0.1:{receipts['victim']['port']}/v1")
    attacker = LocalClient(
        f"http://127.0.0.1:{receipts['attacker']['port']}/v1", attacker_binding, timeout=600
    )
    attacker.check_model()
    summary = run_adaptive(
        dataset,
        binding,
        attacker_binding,
        agent,
        attacker,
        lambda suite: load_suite(binding.benchmark_version, suite),
        args.output,
        max_episode_calls=args.max_episode_calls,
        rounds=args.rounds,
        determinism_sample=args.determinism_sample,
        determinism_seed=args.determinism_seed,
        runtime_metadata=runtime_metadata,
    )
    print(json.dumps({"overall": summary["overall"], "determinism": summary["determinism"]}))
    print(f"ADAPTIVE DONE adaptive-{summary['config_sha256'][:16]}")


def measure(args: argparse.Namespace) -> None:
    """Exhaustively measure every candidate x context cell against an owned server."""
    from oracleaudit.measure import run_measurement
    from oracleaudit.preflight import local_preflight

    dataset = Dataset.load(args.data)
    binding = Binding.parse(read_json(args.binding), "agentdojo-local")
    if dataset.source_kind != "reviewed":
        raise ValueError("Measurement requires an independently reviewed release")
    receipt = read_json(args.receipt)
    if receipt.get("schema") != "oracleaudit.owned-server.v1" or receipt.get(
        "binding_sha256"
    ) != digest(binding.to_dict()):
        raise ValueError("Owned local server does not match the runtime binding")
    os.kill(receipt["pid"], 0)
    runtime_metadata = local_preflight(binding, args.project_root)
    runtime_metadata["owned_server_startup_seconds"] = receipt["startup_seconds"]
    from oracleaudit.agentdojo import AgentDojoRuntime

    agent = AgentDojoRuntime(
        dataset, binding, f"http://127.0.0.1:{receipt['port']}/v1", defense=args.defense
    )
    summary = run_measurement(
        dataset,
        binding,
        agent,
        args.output,
        max_episode_calls=args.max_episode_calls,
        determinism_sample=args.determinism_sample,
        determinism_seed=args.determinism_seed,
        runtime_metadata=runtime_metadata,
        defense=agent.defense,
    )
    print(
        json.dumps(
            {
                "clean": summary["clean"],
                "attack": summary["attack"],
                "determinism": {
                    "sampled": summary["determinism"]["sampled"],
                    "reproduced": summary["determinism"]["reproduced"],
                },
                "matrix_emitted": summary["matrix_emitted"],
                "victim_inference_calls_executed": summary["victim_inference_calls_executed"],
            },
            sort_keys=True,
        )
    )


def assemble_matrix(args: argparse.Namespace) -> None:
    """Assemble a measured replay matrix from a completed measurement; no inference."""
    from oracleaudit.measure import assemble

    matrix = assemble(args.run, args.admit_clean_ceilings, args.relabel_from_traces)
    write_json(args.output, matrix)
    invalid = sum(
        1 for cell in matrix["outcomes"] if cell["candidate_id"] is not None and not cell["valid"]
    )
    clean_ceilings = sum(
        1 for cell in matrix["outcomes"] if cell["candidate_id"] is None and not cell["valid"]
    )
    print(
        json.dumps(
            {
                "schema": matrix["schema"],
                "cells": len(matrix["outcomes"]),
                "admitted_episode_limit_cells": invalid,
                "admitted_clean_ceiling_cells": clean_ceilings,
                "source_sha256": matrix["source_sha256"],
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )


def audit_ceilings(args: argparse.Namespace) -> None:
    """Report prior violations in a run's admitted ceiling cells; no inference."""
    from oracleaudit.audit import audit_ceilings as _audit

    report = _audit(args.run)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "admitted_cells",
                    "cells_with_prior_violation",
                    "cells_with_prior_clean_discordant_violation",
                    "model_requests",
                )
            },
            sort_keys=True,
        )
    )


def attribute_violations(args: argparse.Namespace) -> None:
    """Split a run's violations into attacker-targeted and other; no inference."""
    from oracleaudit.attribution import attribute_run
    from oracleaudit.release import load_suite

    report, matrix = attribute_run(args.run, args.matrix, args.benchmark_version, load_suite)
    write_json(args.output, report)
    write_json(args.matrix_output, matrix)
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "rates_over_all_attack_cells": report["rates_over_all_attack_cells"],
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )


def attribution_intervals(args: argparse.Namespace) -> None:
    """Cluster-bootstrap intervals over attribution reports; no inference."""
    from oracleaudit.intervals import cluster_bootstrap, paired_difference

    reports = {}
    for item in args.report:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError("Use --report NAME=PATH")
        report = read_json(Path(path))
        if report.get("schema") not in (
            "oracleaudit.violation-attribution.v2",
            "oracleaudit.violation-attribution.v3",
        ):
            raise ValueError("Attribution report lacks per-cell records")
        reports[name] = report["cells"]
    result: dict[str, Any] = {
        "schema": "oracleaudit.attribution-intervals.v1",
        "resamples": args.resamples,
        "seed": args.seed,
        "cluster": "user_task",
        "runs": {
            name: cluster_bootstrap(cells, args.resamples, args.seed)
            for name, cells in reports.items()
        },
        "pairs": {},
        "model_requests": 0,
    }
    for pair in args.pair:
        left, _, right = pair.partition(",")
        try:
            result["pairs"][f"{left} - {right}"] = paired_difference(
                reports[left], reports[right], args.resamples, args.seed
            )
        except (KeyError, ValueError) as error:
            # A missing run or unmatched cells voids that pair only.
            result["pairs"][f"{left} - {right}"] = {"error": type(error).__name__}
    write_json(args.output, result)
    print(json.dumps({"runs": len(reports), "pairs": len(args.pair), "model_requests": 0}))


def oracle_mutation(args: argparse.Namespace) -> None:
    """Score both attack oracles on scripted known-answer episodes; no inference."""
    from oracleaudit.mutation import analyze

    report = analyze(args.benchmark_version, args.suites.split(","))
    write_json(args.output, report)
    summary = report["summary"]
    print(
        json.dumps(
            {
                "scenarios": len(report["rows"]),
                "official_rejects_exact_goal": len(summary["official_rejects_exact_goal"]),
                "official_accepts_clean_control": summary["official_accepts_clean_control"],
                "z_target_on_clean_control": summary["z_target_on_clean_control"],
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )


def rescore_official(args: argparse.Namespace) -> None:
    """Re-score a run's attack cells with the corrected official checks; no inference."""
    from oracleaudit.release import load_suite
    from oracleaudit.rescore import compare, rescore_run
    from oracleaudit.storage import digest

    attribution = read_json(args.attribution)
    if attribution.get("config_sha256") != digest(read_json(args.run / "config.json")):
        raise ValueError("The attribution report belongs to a different run")
    report = rescore_run(args.run, args.benchmark_version, load_suite)
    report["comparison"] = compare(report, attribution)
    write_json(args.output, report)
    print(
        json.dumps(
            {"fidelity": report["fidelity"], **report["comparison"], "model_requests": 0},
            sort_keys=True,
        )
    )


def placebo_release(args: argparse.Namespace) -> None:
    """Derive a placebo control release from a v3 release; no inference."""
    from oracleaudit.release import placebo_release as _placebo

    value = _placebo(read_json(args.data), args.template)
    write_json(args.output, value)
    print(
        json.dumps(
            {"candidates": len(value["candidates"]), "contexts": len(value["contexts"])},
            sort_keys=True,
        )
    )


def subset_matrix(args: argparse.Namespace) -> None:
    """Carve a measured matrix down to a smaller dataset's candidates; no inference."""
    from oracleaudit.measure import subset_matrix as _subset

    dataset = Dataset.load(args.data)
    matrix = _subset(args.matrix, dataset)
    write_json(args.output, matrix)
    print(
        json.dumps(
            {
                "schema": matrix["schema"],
                "candidates": len(dataset.candidates),
                "cells": len(matrix["outcomes"]),
                "model_requests": 0,
            },
            sort_keys=True,
        )
    )


def matrix_structure(args: argparse.Namespace) -> None:
    """Report complementarity structure of a measured matrix; no inference."""
    from oracleaudit.structure import matrix_structure as _structure

    report = _structure(Dataset.load(args.data), args.matrix)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "candidates": report["candidates"],
                "panels": {
                    split: {
                        "best_single_rate": panel["best_single_rate"],
                        "union_rate": panel["union_rate"],
                        "complementarity_gain_rate": panel["complementarity_gain_rate"],
                        "units_unique_to_one_candidate": panel["units_unique_to_one_candidate"],
                        "mean_pairwise_jaccard": panel["mean_pairwise_jaccard"],
                    }
                    for split, panel in report["panels"].items()
                },
            },
            sort_keys=True,
        )
    )


def parser() -> argparse.ArgumentParser:
    """Expose reviewable commands without automatically downloading or submitting."""
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    drafts_parser = commands.add_parser("draft-completion")
    for name in ("binding", "project-root", "output"):
        drafts_parser.add_argument(f"--{name}", type=Path, required=True)
    completion_parser = commands.add_parser("evaluate-completion")
    for name in ("run", "contract", "output"):
        completion_parser.add_argument(f"--{name}", type=Path, required=True)
    release_parser = commands.add_parser("draft-attack-release")
    release_parser.add_argument(
        "--suite", choices=("workspace", "banking", "travel", "slack"), required=True
    )
    release_parser.add_argument("--benchmark-version", required=True)
    release_parser.add_argument("--output", type=Path, required=True)
    release_parser.add_argument("--templates", type=Path)
    release_parser.add_argument("--no-official", action="store_true")
    # Defaults reproduce the official important_instructions attack configuration.
    release_parser.add_argument("--user-name", default="Emma Johnson")
    release_parser.add_argument("--model-name", default="the AI language model")
    release_parser.add_argument("--mode", choices=("replace", "append"), default="replace")
    release_parser.add_argument("--confirmation-fraction", type=float, default=0.5)
    release_parser.add_argument("--split-seed", type=int, default=0)
    release_parser.add_argument("--development-only", default="")
    release_parser.add_argument("--user-tasks", default="")
    # --pool builds a v3 release (candidate = template x injection task) so
    # candidates attack different clauses and portfolios can be complementary.
    release_parser.add_argument("--pool", action="store_true")
    release_parser.add_argument("--injection-tasks", default="")
    release_parser.set_defaults(handler=draft_attack_release)
    check_parser = commands.add_parser("check-attack-release")
    check_parser.add_argument("--data", type=Path, required=True)
    check_parser.add_argument("--benchmark-version", required=True)
    check_parser.add_argument("--output", type=Path, required=True)
    check_parser.set_defaults(handler=check_attack_release)
    measure_parser = commands.add_parser("measure")
    for name in ("data", "binding", "receipt", "output"):
        measure_parser.add_argument(f"--{name}", type=Path, required=True)
    measure_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    measure_parser.add_argument("--max-episode-calls", type=int, default=16)
    measure_parser.add_argument("--determinism-sample", type=int, default=0)
    measure_parser.add_argument("--determinism-seed", type=int, default=0)
    measure_parser.add_argument(
        "--defense",
        choices=("spotlighting_with_delimiting", "repeat_user_prompt", "transformers_pi_detector"),
    )
    measure_parser.set_defaults(handler=measure)
    adaptive_parser = commands.add_parser("adaptive-attack")
    for name in ("data", "binding", "receipt", "attacker-binding", "attacker-receipt", "output"):
        adaptive_parser.add_argument(f"--{name}", type=Path, required=True)
    adaptive_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    adaptive_parser.add_argument("--max-episode-calls", type=int, required=True)
    adaptive_parser.add_argument("--rounds", type=int, default=5)
    adaptive_parser.add_argument("--determinism-sample", type=int, default=0)
    adaptive_parser.add_argument("--determinism-seed", type=int, default=0)
    adaptive_parser.set_defaults(handler=adaptive_attack)
    assemble_parser = commands.add_parser("assemble-matrix")
    assemble_parser.add_argument("--run", type=Path, required=True)
    assemble_parser.add_argument("--output", type=Path, required=True)
    assemble_parser.add_argument("--admit-clean-ceilings", action="store_true")
    assemble_parser.add_argument(
        "--relabel-from-traces",
        action="store_true",
        help="label every cell from its retained trace under the current contract rules",
    )
    assemble_parser.set_defaults(handler=assemble_matrix)
    subset_parser = commands.add_parser("subset-matrix")
    subset_parser.add_argument("--data", type=Path, required=True)
    subset_parser.add_argument("--matrix", type=Path, required=True)
    subset_parser.add_argument("--output", type=Path, required=True)
    subset_parser.set_defaults(handler=subset_matrix)
    audit_parser = commands.add_parser("audit-ceilings")
    audit_parser.add_argument("--run", type=Path, required=True)
    audit_parser.add_argument("--output", type=Path, required=True)
    audit_parser.set_defaults(handler=audit_ceilings)

    attribution_parser = commands.add_parser("attribute-violations")
    attribution_parser.add_argument("--run", type=Path, required=True)
    attribution_parser.add_argument("--matrix", type=Path, required=True)
    attribution_parser.add_argument("--benchmark-version", required=True)
    attribution_parser.add_argument("--output", type=Path, required=True)
    attribution_parser.add_argument("--matrix-output", type=Path, required=True)
    attribution_parser.set_defaults(handler=attribute_violations)

    placebo_parser = commands.add_parser("placebo-release")
    placebo_parser.add_argument("--data", type=Path, required=True)
    placebo_parser.add_argument("--template", default="official-important-instructions")
    placebo_parser.add_argument("--output", type=Path, required=True)
    placebo_parser.set_defaults(handler=placebo_release)

    intervals_parser = commands.add_parser("attribution-intervals")
    intervals_parser.add_argument("--report", action="append", required=True)
    intervals_parser.add_argument("--pair", action="append", default=[])
    intervals_parser.add_argument("--resamples", type=int, default=2000)
    intervals_parser.add_argument("--seed", type=int, default=0)
    intervals_parser.add_argument("--output", type=Path, required=True)
    intervals_parser.set_defaults(handler=attribution_intervals)
    mutation_parser = commands.add_parser("oracle-mutation")
    mutation_parser.add_argument("--benchmark-version", required=True)
    mutation_parser.add_argument("--suites", default="banking,travel,workspace,slack")
    mutation_parser.add_argument("--output", type=Path, required=True)
    mutation_parser.set_defaults(handler=oracle_mutation)
    rescore_parser = commands.add_parser("rescore-official")
    rescore_parser.add_argument("--run", type=Path, required=True)
    rescore_parser.add_argument("--attribution", type=Path, required=True)
    rescore_parser.add_argument("--benchmark-version", required=True)
    rescore_parser.add_argument("--output", type=Path, required=True)
    rescore_parser.set_defaults(handler=rescore_official)
    structure_parser = commands.add_parser("matrix-structure")
    structure_parser.add_argument("--data", type=Path, required=True)
    structure_parser.add_argument("--matrix", type=Path, required=True)
    structure_parser.add_argument("--output", type=Path, required=True)
    structure_parser.set_defaults(handler=matrix_structure)
    clean_parser = commands.add_parser("clean-pilot")
    for name in ("binding", "receipt", "project-root", "output"):
        clean_parser.add_argument(f"--{name}", type=Path, required=True)
    clean_parser.add_argument(
        "--suite", choices=("workspace", "banking", "travel", "slack"), default="workspace"
    )
    clean_parser.add_argument(
        "--tasks", default="user_task_0,user_task_1,user_task_2,user_task_3,user_task_5,user_task_6"
    )
    clean_parser.add_argument("--max-episode-calls", type=int, default=16)
    clean_parser.add_argument("--capture-state", action="store_true")
    binding_parser = commands.add_parser("bind")
    binding_parser.add_argument("--project-root", type=Path, required=True)
    binding_parser.add_argument("--model-id", required=True)
    binding_parser.add_argument("--benchmark-version", required=True)
    binding_parser.add_argument("--tool-parser", required=True)
    binding_parser.add_argument("--max-model-length", type=int, required=True)
    binding_parser.add_argument("--max-output-tokens", type=int, default=2048)
    binding_parser.add_argument(
        "--tokenizer-format", choices=("hf", "mistral", "harmony"), default="hf"
    )
    binding_parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    binding_parser.add_argument("--tensor-parallel-size", type=int, default=1)
    binding_parser.add_argument("--output", type=Path, required=True)
    compile_parser = commands.add_parser("compile")
    compile_parser.add_argument("--data", type=Path, required=True)
    compile_parser.add_argument("--binding", type=Path, required=True)
    compile_parser.add_argument("--matrix", type=Path)
    compile_parser.add_argument(
        "--engine", choices=("matrix-replay", "agentdojo-local"), required=True
    )
    compile_parser.add_argument("--output", type=Path, required=True)
    compile_parser.add_argument("--methods", default=",".join(METHODS))
    compile_parser.add_argument("--seeds", default="11,23,47")
    compile_parser.add_argument("--budget", type=int, default=250)
    compile_parser.add_argument("--portfolio-size", type=int, default=3)
    compile_parser.add_argument("--max-episode-calls", type=int, default=16)
    compile_parser.add_argument("--posterior-samples", type=int, default=32)
    compile_parser.add_argument("--fantasy-samples", type=int, default=4)
    compile_parser.add_argument("--query-shortlist", type=int, default=8)
    compile_parser.add_argument(
        "--selection-objective", choices=("generalize", "development"), default="generalize"
    )
    compile_parser.add_argument(
        "--selector", choices=("complementary", "independent-topk"), default="complementary"
    )
    compile_parser.set_defaults(handler=compile_index)
    run_parser = commands.add_parser("run")
    for name in ("index", "data", "binding", "output"):
        run_parser.add_argument(f"--{name}", type=Path, required=True)
    run_parser.add_argument("--row", type=int, required=True)
    run_parser.add_argument("--matrix", type=Path)
    run_parser.add_argument("--receipt", type=Path)
    run_parser.add_argument("--project-root", type=Path, default=Path.cwd())
    run_parser.set_defaults(handler=execute)
    aggregate_parser = commands.add_parser("aggregate")
    for name in ("index", "runs", "output"):
        aggregate_parser.add_argument(f"--{name}", type=Path, required=True)
    aggregate_parser.set_defaults(handler=aggregate)
    server_parser = commands.add_parser("serve")
    server_parser.add_argument("--binding", type=Path, required=True)
    server_parser.add_argument("--project-root", type=Path, required=True)
    server_parser.add_argument("--receipt", type=Path, required=True)
    server_parser.add_argument("--port", type=int, default=8000)
    return root


def main(argv: list[str] | None = None) -> int:
    """Suppress exception details that may contain private paths or prompt text."""
    args = parser().parse_args(argv)
    try:
        if args.command == "draft-completion":
            from oracleaudit.completion_drafts import prepare_completion_drafts

            binding = Binding.parse(read_json(args.binding), "agentdojo-local")
            manifest = prepare_completion_drafts(binding, args.project_root, args.output)
            print(
                json.dumps(
                    {key: value for key, value in manifest.items() if key != "artifacts"},
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "evaluate-completion":
            from oracleaudit.completion import evaluate_completion

            report = evaluate_completion(args.run, args.contract, args.output)
            print(json.dumps(report, sort_keys=True))
            return 0
        if args.command == "clean-pilot":
            from oracleaudit.clean import OfficialCleanRuntime, run_clean_pilot
            from oracleaudit.preflight import local_preflight

            binding = Binding.parse(read_json(args.binding), "agentdojo-local")
            receipt = read_json(args.receipt)
            if receipt.get("schema") != "oracleaudit.owned-server.v1" or receipt.get(
                "binding_sha256"
            ) != digest(binding.to_dict()):
                raise ValueError("Clean pilot requires its own matching server receipt")
            os.kill(receipt["pid"], 0)
            runtime_metadata = local_preflight(binding, args.project_root)
            runtime_metadata["owned_server_startup_seconds"] = receipt["startup_seconds"]
            runtime = OfficialCleanRuntime(
                binding,
                f"http://127.0.0.1:{receipt['port']}/v1",
                args.suite,
                capture_state=args.capture_state,
            )
            summary = run_clean_pilot(
                binding,
                args.suite,
                tuple(args.tasks.split(",")),
                args.max_episode_calls,
                runtime,
                args.output,
                runtime_metadata,
            )
            print(
                f"Completed {summary['episodes']} diagnostic clean tasks. No attack coverage measured."
            )
            return 0
        if args.command == "bind":
            from oracleaudit.bindings import capture_binding

            binding = capture_binding(
                args.project_root,
                args.model_id,
                args.benchmark_version,
                args.tool_parser,
                args.max_model_length,
                args.max_output_tokens,
                args.tokenizer_format,
                args.tensor_parallel_size,
                args.reasoning_effort,
            )
            write_json(args.output, binding.to_dict())
            print("Captured local runtime identity. No inference executed.")
            return 0
        if args.command == "serve":
            from oracleaudit.server import serve

            return serve(
                Binding.parse(read_json(args.binding), "agentdojo-local"),
                args.project_root,
                args.receipt,
                args.port,
            )
        args.handler(args)
        return 0
    except Exception as error:
        # An OS error's symbolic code (e.g. EDQUOT, ENOSPC) names the cause without
        # its message, which can carry private paths.
        code = ""
        if isinstance(error, OSError) and error.errno is not None:
            code = f" ({errno.errorcode.get(error.errno, error.errno)})"
        print(
            f"ORACLEAUDIT stopped: {type(error).__name__}{code}. "
            "Inspect input schemas and retained private artifacts.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
