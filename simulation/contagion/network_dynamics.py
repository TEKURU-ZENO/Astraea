"""Live Ecosystem Contagion Propagator connecting Digital Twin Banks with Engine 08 Clearing/DebtRank."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from models.systemic_risk.contagion import DebtRankContagionModel, EisenbergNoeClearingEngine
from simulation.agent_behaviour.agents import BankAgent


class ContagionStepSnapshot(BaseModel):
    step: int
    insolvent_banks: list[str]
    clearing_shortfall: float
    max_bank_debtrank: float
    total_bank_equity_remaining: float


class EcosystemContagionPropagator:
    """Evaluates interbank clearing cascades & DebtRank fragility at each Digital Twin timestep."""

    def __init__(self) -> None:
        self.clearing = EisenbergNoeClearingEngine()
        self.debtrank = DebtRankContagionModel()

    def evaluate_step(
        self,
        step: int,
        banks: list[BankAgent],
        interbank_liabilities: np.ndarray,
    ) -> ContagionStepSnapshot:
        names = [b.agent_id for b in banks]
        ext_assets = np.array([max(0.0, b.liquid_assets) for b in banks], dtype=np.float64)
        equities = np.array([max(1e-3, b.tier1_capital) for b in banks], dtype=np.float64)

        clr = self.clearing.clear(names, interbank_liabilities, ext_assets)
        for b in banks:
            if b.agent_id in clr.defaulted_institutions or b.tier1_capital <= 0.0:
                b.insolvent = True

        ranking = self.debtrank.rank_systemic_importance(names, interbank_liabilities.T, equities)
        max_dr = ranking[0].system_debtrank if ranking else 0.0
        return ContagionStepSnapshot(
            step=step,
            insolvent_banks=[b.agent_id for b in banks if b.insolvent],
            clearing_shortfall=clr.system_shortfall,
            max_bank_debtrank=max_dr,
            total_bank_equity_remaining=round(float(sum(max(0.0, b.tier1_capital) for b in banks)), 2),
        )
