"""Command-line interface for inspecting ASTRAEA Phase 0 research & governance state."""

from __future__ import annotations

import argparse
import sys

from astraea import PROGRAMME_NAME, RESEARCH_THESIS, __version__
from astraea.config import AstraeaConfig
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
    return 2
