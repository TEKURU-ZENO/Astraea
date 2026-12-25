"""Multi-Agent Financial Ecosystem Actors for Engine 12 (Financial Digital Twin)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BorrowerAgent:
    agent_id: str
    bank_id: str
    monthly_income: float
    debt_balance: float
    interest_rate: float
    cash_buffer: float
    credit_quality_z: float
    defaulted: bool = False
    default_step: int | None = None


@dataclass
class BusinessAgent:
    agent_id: str
    bank_id: str
    sector: str
    base_revenue: float
    debt_obligation: float
    cash_buffer: float
    supplier_ids: list[str] = field(default_factory=list)
    defaulted: bool = False
    default_step: int | None = None


@dataclass
class BankAgent:
    agent_id: str
    tier1_capital: float
    initial_capital: float
    liquid_assets: float
    insolvent: bool = False
    cumulative_credit_loss: float = 0.0
    cumulative_fraud_loss: float = 0.0


@dataclass
class MerchantAgent:
    agent_id: str
    category: str
    base_volume: float
    chargeback_loss: float = 0.0


@dataclass
class FraudsterAgent:
    agent_id: str
    tactic: str = "ato_burst"  # ato_burst | mule_ring | structuring
    skill_level: float = 0.65
    times_caught: int = 0
    total_stolen: float = 0.0
    tactic_shifts: int = 0

    def adapt_if_caught(self) -> None:
        """Evolve attack tactic after repeated detections to test blue-team resilience."""
        self.times_caught += 1
        if self.times_caught % 3 == 0:
            order = ("ato_burst", "mule_ring", "structuring")
            cur = order.index(self.tactic) if self.tactic in order else 0
            self.tactic = order[(cur + 1) % len(order)]
            self.skill_level = min(0.95, self.skill_level + 0.06)
            self.tactic_shifts += 1


@dataclass
class InvestigatorAgent:
    agent_id: str
    budget_per_step: float
    cost_per_case: float = 25.0
    accuracy: float = 0.92


@dataclass
class RegulatorAgent:
    agent_id: str = "central_regulator"
    min_capital_ratio: float = 0.08
    countercyclical_buffer_active: bool = False
    interventions_triggered: int = 0
