"""Deterministic Macroeconomic Shock Engine for Engine 12 Counterfactual World Replays."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class MacroShockSpec(BaseModel):
    """Configurable macroeconomic shock injection for controlled counterfactual experiments."""

    name: str = "baseline"
    shock_start_step: int = 6
    shock_duration_steps: int = 6
    rate_hike_pct: float = 0.0  # e.g. +2.5% policy rate jump
    unemployment_jump_pct: float = 0.0  # e.g. +3.0% unemployment jump
    demand_contraction_pct: float = 0.0  # e.g. -0.18 business revenue drop
    inflation_spike_pct: float = 0.0


class MacroStateStep(BaseModel):
    step: int
    policy_rate: float
    unemployment_rate: float
    inflation_rate: float
    demand_index: float
    macro_stress_z: float


class EconomicEnvironment:
    """Generates reproducible AR(1) macro paths + injected counterfactual shocks from a fixed seed."""

    def generate_path(
        self,
        n_steps: int,
        shock: MacroShockSpec,
        seed: int = 42,
    ) -> list[MacroStateStep]:
        rng = np.random.default_rng(seed)
        rate = 4.0
        unemp = 4.2
        infl = 2.4
        demand = 1.0

        # Pre-draw idiosyncratic macro innovations so baseline & shocked worlds share identical noise!
        eps_r = rng.normal(0.0, 0.12, size=n_steps)
        eps_u = rng.normal(0.0, 0.15, size=n_steps)
        eps_i = rng.normal(0.0, 0.15, size=n_steps)
        eps_d = rng.normal(0.0, 0.015, size=n_steps)

        path: list[MacroStateStep] = []
        for t in range(n_steps):
            in_shock = shock.shock_start_step <= t < (shock.shock_start_step + shock.shock_duration_steps)
            rate = max(0.25, 0.85 * rate + 0.15 * 4.0 + eps_r[t] + (shock.rate_hike_pct / max(1, shock.shock_duration_steps) if in_shock else 0.0))
            unemp = max(2.5, 0.85 * unemp + 0.15 * 4.2 + eps_u[t] + (shock.unemployment_jump_pct / max(1, shock.shock_duration_steps) if in_shock else 0.0))
            infl = max(0.0, 0.80 * infl + 0.20 * 2.4 + eps_i[t] + (shock.inflation_spike_pct / max(1, shock.shock_duration_steps) if in_shock else 0.0))
            demand = max(0.55, 0.85 * demand + 0.15 * 1.0 + eps_d[t] - (shock.demand_contraction_pct / max(1, shock.shock_duration_steps) if in_shock else 0.0))

            # Standardized composite stress index (z < 0 = adverse recession)
            stress_z = -(
                0.45 * (unemp - 4.2) + 0.25 * (rate - 4.0) + 4.0 * (1.0 - demand)
            )
            path.append(
                MacroStateStep(
                    step=t,
                    policy_rate=round(float(rate), 4),
                    unemployment_rate=round(float(unemp), 4),
                    inflation_rate=round(float(infl), 4),
                    demand_index=round(float(demand), 4),
                    macro_stress_z=round(float(stress_z), 4),
                )
            )
        return path
