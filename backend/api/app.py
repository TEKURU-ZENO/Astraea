"""ASTRAEA Enterprise FastAPI Gateway & Command Centre Server (Phase 10 / P7 Experience)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from astraea.config import AstraeaConfig
from backend.identity.auth import verify_signed_token
from backend.orchestration.orchestrator import ASTRAEAOrchestrator
from governance.security.rbac import AccessControlEngine, Permission, Principal
from infrastructure.monitoring.metrics import MetricsRegistry
from models.decision.optimizer import InvestigationCandidate
from research.datasets.catalog import list_datasets
from research.hypotheses.registry import list_experiment_arms, list_hypotheses


class EntityInvestigationRequest(BaseModel):
    entity_id: str = "corp_apex_001"
    baseline_pd_ttc: float = Field(default=0.08, ge=0.001, le=0.95)
    exposure_ead: float = Field(default=150_000.0, gt=0.0)
    lgd: float = Field(default=0.50, ge=0.05, le=1.0)
    days_past_due: int = Field(default=35, ge=0)
    fraud_score: float = Field(default=0.64, ge=0.0, le=1.0)
    shared_device_peers: int = Field(default=3, ge=0)
    circular_flow_detected: bool = True
    macro_z: float = Field(default=-1.25, ge=-4.5, le=3.0)
    open_case: bool = True


class MacroStressRequest(BaseModel):
    n_obligors: int = Field(default=400, ge=50, le=5000)
    mean_pd_ttc: float = Field(default=0.08, ge=0.005, le=0.50)
    mean_ead: float = Field(default=50_000.0, gt=0.0)
    lgd: float = Field(default=0.50, ge=0.05, le=1.0)
    rate_shock_bps: float = Field(default=200.0, ge=-200.0, le=600.0)
    unemployment_shock_pct: float = Field(default=2.0, ge=-2.0, le=8.0)
    capital_ratio: float = Field(default=0.16, ge=0.04, le=0.60)


class ContagionRequest(BaseModel):
    shocked_liquid_assets_ratio: float = Field(default=0.20, ge=0.0, le=1.0)


class DigitalTwinRequest(BaseModel):
    rate_hike_pct: float = Field(default=2.5, ge=0.0, le=8.0)
    unemployment_jump_pct: float = Field(default=3.0, ge=0.0, le=10.0)
    demand_contraction_pct: float = Field(default=0.20, ge=0.0, le=0.50)
    n_steps: int = Field(default=12, ge=4, le=24)
    seed: int = 42


class DecisionOptimizeRequest(BaseModel):
    budget: float = Field(default=1000.0, gt=0.0)
    candidates: list[InvestigationCandidate] | None = None


class CaseDispositionRequest(BaseModel):
    status: Literal["in_review", "escalated", "closed_confirmed", "closed_false_positive"]
    notes: str = ""


def create_app(config: AstraeaConfig | None = None) -> FastAPI:
    """Create and wire the full ASTRAEA FastAPI Gateway."""
    app = FastAPI(
        title="ASTRAEA Financial Intelligence Command Centre API",
        version="0.1.0",
        description="Unified Temporal Financial Intelligence under Uncertainty — 7 Planes, 12 Engines.",
    )
    orch = ASTRAEAOrchestrator(config=config)
    rbac = AccessControlEngine()
    metrics = MetricsRegistry()
    web_index = Path(__file__).resolve().parents[2] / "apps" / "web" / "index.html"

    app.state.orchestrator = orch
    app.state.metrics = metrics

    @app.middleware("http")
    async def _track_metrics(request: Request, call_next: Any) -> Any:
        t0 = time.perf_counter()
        is_err = False
        try:
            resp = await call_next(request)
            is_err = resp.status_code >= 500
            return resp
        except Exception:
            is_err = True
            raise
        finally:
            metrics.observe(request.url.path, (time.perf_counter() - t0) * 1000.0, is_error=is_err)

    def _get_principal(
        authorization: str | None = Header(default=None),
    ) -> Principal:
        """Fail-closed Bearer authentication: never accepts unauthenticated callers or X-ASTRAEA-Role headers."""
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=401,
                detail="Missing Bearer authorization token. Unauthenticated access is disabled.",
            )
        try:
            return verify_signed_token(authorization[7:].strip())
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    def _require(perm: Permission) -> Any:
        def _dep(principal: Principal = Depends(_get_principal)) -> Principal:
            ok, reason = rbac.authorize(principal, perm)
            if not ok:
                raise HTTPException(status_code=403, detail=reason)
            return principal

        return _dep

    @app.get("/", response_class=HTMLResponse)
    def serve_command_centre() -> str:
        if web_index.exists():
            return web_index.read_text(encoding="utf-8")
        return "<h1>ASTRAEA Command Centre</h1><p>API running at /docs</p>"

    @app.get("/health")
    def health() -> dict[str, Any]:
        chain_ok, _ = orch.audit.verify_chain()
        return {"status": "ok", "version": "0.1.0", "audit_chain_intact": chain_ok}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        chain_ok, _ = orch.audit.verify_chain()
        return metrics.render_prometheus(
            benchmark_runs=orch.bench_ledger.count(),
            audit_events=orch.audit.count(),
            audit_ok=chain_ok,
        )

    @app.get("/api/v1/overview")
    def overview(_: Principal = Depends(_require(Permission.READ_OVERVIEW))) -> dict[str, Any]:
        return orch.get_global_overview()

    @app.get("/api/v1/research/catalog")
    def research_catalog(_: Principal = Depends(_require(Permission.READ_OVERVIEW))) -> dict[str, Any]:
        return {
            "hypotheses": [h.model_dump() for h in list_hypotheses()],
            "experiment_arms": [a.model_dump() for a in list_experiment_arms()],
            "datasets": [d.model_dump() for d in list_datasets()],
        }

    @app.get("/api/v1/benchmarks")
    def list_benchmarks(
        real_only: bool = False,
        _: Principal = Depends(_require(Permission.READ_OVERVIEW)),
    ) -> dict[str, Any]:
        runs = orch.bench_ledger.query()
        if real_only:
            runs = [r for r in runs if not r.is_synthetic]
        return {"count": len(runs), "runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/api/v1/audit/verify")
    def verify_audit(_: Principal = Depends(_require(Permission.VERIFY_AUDIT))) -> dict[str, Any]:
        ok, errors = orch.audit.verify_chain()
        return {"intact": ok, "event_count": orch.audit.count(), "errors": errors}

    @app.post("/api/v1/investigate/entity")
    def investigate_entity(
        req: EntityInvestigationRequest,
        principal: Principal = Depends(_require(Permission.RUN_INVESTIGATION)),
    ) -> dict[str, Any]:
        brief = orch.investigate_entity(
            entity_id=req.entity_id,
            baseline_pd_ttc=req.baseline_pd_ttc,
            exposure_ead=req.exposure_ead,
            lgd=req.lgd,
            days_past_due=req.days_past_due,
            fraud_score=req.fraud_score,
            shared_device_peers=req.shared_device_peers,
            circular_flow_detected=req.circular_flow_detected,
            macro_z=req.macro_z,
            open_case=req.open_case,
            actor=principal.user_id,
        )
        return brief.model_dump(mode="json")

    @app.get("/api/v1/network/graph")
    def network_graph(_: Principal = Depends(_require(Permission.RUN_INVESTIGATION))) -> dict[str, Any]:
        return orch.get_network_graph_payload()

    @app.post("/api/v1/scenarios/macro-stress")
    def macro_stress(
        req: MacroStressRequest,
        _: Principal = Depends(_require(Permission.RUN_STRESS_SCENARIO)),
    ) -> dict[str, Any]:
        return orch.run_macro_stress_scenario(**req.model_dump())

    @app.post("/api/v1/scenarios/contagion")
    def contagion(
        req: ContagionRequest,
        _: Principal = Depends(_require(Permission.RUN_STRESS_SCENARIO)),
    ) -> dict[str, Any]:
        return orch.run_contagion_scenario(shocked_liquid_assets_ratio=req.shocked_liquid_assets_ratio)

    @app.post("/api/v1/scenarios/digital-twin")
    def digital_twin(
        req: DigitalTwinRequest,
        _: Principal = Depends(_require(Permission.RUN_STRESS_SCENARIO)),
    ) -> dict[str, Any]:
        return orch.run_digital_twin_scenario(**req.model_dump())

    @app.post("/api/v1/decision/optimize")
    def optimize_decisions(
        req: DecisionOptimizeRequest,
        _: Principal = Depends(_require(Permission.OPTIMIZE_DECISIONS)),
    ) -> dict[str, Any]:
        cands = req.candidates
        if not cands:
            # Built-in realistic mixed-exposure SOC alert queue for live interactive testing
            cands = [
                InvestigationCandidate(case_id=f"alert_hi_amt_{i}", entity_id=f"corp_{i}", queue="aml_network", risk_probability=0.72 + 0.03 * i, expected_loss_exposure=18_000 + 4_500 * i, epistemic_uncertainty=0.05, investigation_cost=45.0)
                for i in range(6)
            ] + [
                InvestigationCandidate(case_id=f"alert_micro_{i}", entity_id=f"card_{i}", queue="fraud", risk_probability=0.93, expected_loss_exposure=35.0 + 5.0 * i, epistemic_uncertainty=0.02, investigation_cost=25.0)
                for i in range(8)
            ] + [
                InvestigationCandidate(case_id=f"alert_mid_{i}", entity_id=f"sme_{i}", queue="credit_review", risk_probability=0.58 + 0.04 * i, expected_loss_exposure=6_500.0 + 1_200 * i, epistemic_uncertainty=0.09, investigation_cost=35.0)
                for i in range(6)
            ]
        opt, base = orch.decision_engine.compare_against_score_baseline(cands, budget=req.budget)
        return {
            "milp_expected_utility": opt.model_dump(),
            "greedy_score_only": base.model_dump(),
            "utility_gain_over_score_only": round(opt.expected_net_utility - base.expected_net_utility, 2),
        }

    @app.get("/api/v1/cases")
    def list_cases(_: Principal = Depends(_require(Permission.READ_OVERVIEW))) -> dict[str, Any]:
        items = orch.cases.list_cases(limit=50)
        return {"count": len(items), "cases": [c.model_dump(mode="json") for c in items]}

    @app.post("/api/v1/cases/{case_id}/disposition")
    def disposition_case(
        case_id: str,
        req: CaseDispositionRequest,
        principal: Principal = Depends(_require(Permission.DISPOSITION_CASE)),
    ) -> dict[str, Any]:
        try:
            updated = orch.cases.disposition_case(
                case_id=case_id,
                new_status=req.status,
                investigator=principal.user_id,
                notes=req.notes,
            )
            return updated.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
