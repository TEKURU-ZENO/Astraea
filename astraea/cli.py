"""Command-line interface for inspecting ASTRAEA Phase 0 research & governance state."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from astraea import PROGRAMME_NAME, RESEARCH_THESIS, __version__
from astraea.config import AstraeaConfig
from astraea.reproducibility import canonical_json
from governance.audit.ledger import AuditLedger
from research.benchmarks.ledger import BenchmarkLedger
from research.datasets.catalog import list_datasets
from research.hypotheses.registry import list_experiment_arms, list_hypotheses


def _cmd_status(cfg: AstraeaConfig) -> int:
    cfg.ensure_directories()
    bench = BenchmarkLedger(cfg.benchmark_db_path)
    audit = AuditLedger(cfg.audit_db_path)
    chain_ok, errors = audit.verify_chain()

    print(f"{PROGRAMME_NAME} v{__version__} — {RESEARCH_THESIS}")
    print(f"Environment     : {cfg.env} (local-first storage={cfg.storage_backend}, bus={cfg.event_bus_backend})")
    print(f"Workspace       : {cfg.workspace_root}")
    print(f"Hypotheses      : {len(list_hypotheses())} flagship RQs, {len(list_experiment_arms())} central experiment arms")
    print(f"Dataset Catalog : {len(list_datasets())} registered datasets/sources")
    print(f"Benchmark Runs  : {bench.count()}")
    print(f"Audit Events    : {audit.count()} (hash-chain intact: {chain_ok})")
    if not chain_ok:
        for err in errors:
            print(f"  [AUDIT ERROR] {err}", file=sys.stderr)
        return 1
    return 0


def _cmd_hypotheses() -> int:
    for h in list_hypotheses():
        print(f"[{h.rq_id}/{h.hypothesis_id}] {h.question}")
        print(f"  Hypothesis : {h.statement}")
        print(f"  Metrics    : {', '.join(h.primary_metrics)}")
        print(f"  Paper      : {h.target_paper}\n")
    return 0


def _cmd_arms() -> int:
    for arm in list_experiment_arms():
        print(f"[{arm.arm_id}] {arm.name}")
        print(f"  {arm.description}")
        print(
            f"  Flags: shared_rep={arm.includes_shared_representation}, "
            f"temporal_graph={arm.includes_temporal_graph}, "
            f"uncertainty={arm.includes_uncertainty}, "
            f"causal_decision={arm.includes_causal_and_decision}\n"
        )
    return 0


def _cmd_datasets() -> int:
    for ds in list_datasets():
        tag = "SYNTHETIC" if ds.is_synthetic else "REAL"
        print(f"- {ds.dataset_id:22s} | {tag:9s} | {ds.modality:16s} | {ds.name}")
        print(f"    License: {ds.license_summary}")
    return 0


def _cmd_audit_verify(cfg: AstraeaConfig) -> int:
    cfg.ensure_directories()
    audit = AuditLedger(cfg.audit_db_path)
    ok, errors = audit.verify_chain()
    if ok:
        print(f"Audit ledger verified OK ({audit.count()} events).")
        return 0
    print("Audit ledger verification FAILED:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def _cmd_export_results(cfg: AstraeaConfig, output_dir: Path) -> int:
    """Export machine-readable benchmark ledger, summary JSON, and verified audit trail for Git tracking."""
    cfg.ensure_directories()
    bench = BenchmarkLedger(cfg.benchmark_db_path)
    audit = AuditLedger(cfg.audit_db_path)
    chain_ok, errors = audit.verify_chain()
    if not chain_ok:
        print("Refusing to export results: audit hash-chain verification FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    entries = bench.query()

    # 1. Export append-only JSONL snapshot of all validated benchmark runs
    bench_jsonl = output_dir / "benchmark_ledger.jsonl"
    with bench_jsonl.open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(canonical_json(entry.model_dump(mode="json")) + "\n")

    # 2. Export human- and machine-readable benchmark summary JSON
    summary_runs = []
    by_engine: dict[str, int] = {}
    for entry in entries:
        by_engine[entry.engine_id] = by_engine.get(entry.engine_id, 0) + 1
        summary_runs.append(
            {
                "run_id": entry.run_id,
                "recorded_at_utc": entry.recorded_at_utc.astimezone(timezone.utc).isoformat(),
                "engine_id": entry.engine_id,
                "model_name": entry.model_name,
                "experiment_arm": entry.experiment_arm,
                "dataset_id": entry.dataset_id,
                "dataset_version": entry.dataset_version,
                "is_synthetic": entry.is_synthetic,
                "primary_metric": {
                    "name": entry.primary_metric_name,
                    "value": entry.primary_metric_value,
                    "ci_95": list(entry.primary_metric_ci) if entry.primary_metric_ci else None,
                },
                "calibration": {
                    "ece": entry.calibration_ece,
                    "brier": entry.calibration_brier,
                },
                "p_value_vs_baseline": entry.p_value_vs_baseline,
                "leakage_check_passed": entry.leakage_check_passed,
                "git_commit": entry.reproducibility.git_commit,
                "git_tree_sha": entry.reproducibility.git_tree_sha,
                "git_dirty": entry.reproducibility.git_dirty,
                "lockfile_hash": entry.reproducibility.lockfile_hash,
                "dataset_content_hash": entry.reproducibility.dataset_content_hash,
                "split_protocol": entry.split_protocol.model_dump(mode="json"),
                "metrics": entry.metrics,
                "notes": entry.notes,
            }
        )

    summary_payload = {
        "programme": PROGRAMME_NAME,
        "version": __version__,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runs": len(entries),
        "real_dataset_runs": sum(1 for e in entries if not e.is_synthetic),
        "synthetic_dataset_runs": sum(1 for e in entries if e.is_synthetic),
        "all_leakage_checks_passed": all(e.leakage_check_passed for e in entries),
        "audit_events_count": audit.count(),
        "audit_chain_intact": chain_ok,
        "runs_by_engine": dict(sorted(by_engine.items())),
        "runs": summary_runs,
    }
    summary_json = output_dir / "benchmark_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    # 3. Export verified cryptographic audit trail JSONL
    audit_out = output_dir / "audit_trail.jsonl"
    if audit.jsonl_path.exists():
        audit_out.write_text(audit.jsonl_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        f"Exported {len(entries)} benchmark runs and {audit.count()} verified audit events to {output_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="astraea",
        description="ASTRAEA Quantitative AI Research Programme CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show workspace, ledger, and audit chain status")
    sub.add_parser("hypotheses", help="List flagship research questions and hypotheses")
    sub.add_parser("arms", help="List central Unified vs. Isolated experiment arms (Models A-D)")
    sub.add_parser("datasets", help="List licensed/reviewed benchmark datasets")
    sub.add_parser("audit-verify", help="Verify cryptographic hash-chain integrity of audit ledger")
    exp_parser = sub.add_parser(
        "export-results",
        help="Export machine-readable benchmark ledger, summary JSON, and audit trail for version control",
    )
    exp_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("research/benchmarks/results"),
        help="Destination directory for exported JSON/JSONL benchmark artifacts",
    )
    bench_parser = sub.add_parser(
        "benchmark",
        help="Run the unified ASBP-2 benchmark harness for all engines or a single registered lane",
    )
    bench_parser.add_argument("--confirmatory", action="store_true", help="Enforce clean Git working tree (git_dirty==False)")
    bench_parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap replicates (default 2000)")
    bench_parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    bench_parser.add_argument("--fast", action="store_true", help="Fast mode for smoke tests")

    args = parser.parse_args(argv)
    cfg = AstraeaConfig.from_env()

    if args.command == "status":
        return _cmd_status(cfg)
    if args.command == "hypotheses":
        return _cmd_hypotheses()
    if args.command == "arms":
        return _cmd_arms()
    if args.command == "datasets":
        return _cmd_datasets()
    if args.command == "audit-verify":
        return _cmd_audit_verify(cfg)
    if args.command == "export-results":
        return _cmd_export_results(cfg, args.output_dir)
    if args.command == "benchmark":
        from research.benchmarks.runners.run_all_v2 import run_full_asbp2_suite

        run_full_asbp2_suite(
            confirmatory=args.confirmatory,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            fast=args.fast,
        )
        return 0
    return 2
