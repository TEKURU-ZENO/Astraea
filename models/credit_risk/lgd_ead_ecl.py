"""LGD, EAD (CCF), IFRS 9 Multi-Horizon Discounted ECL, and Basel III IRB Capital."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class HurdleLGDModel:
    """Two-stage Loss Given Default model: P(cure / full recovery) + conditional loss severity.

    Incorporates collateral coverage haircut and bounds all predictions strictly in [0, 1].
    """

    def __init__(self, seed: int = 42) -> None:
        self.name = "hurdle_lgd_model"
        self._cure_clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=seed)
        self._sev_reg = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=seed)
        self._has_cures = False
        self._mean_lgd = 0.45

    def fit(self, X_defaulted: np.ndarray, lgd_observed: np.ndarray) -> HurdleLGDModel:
        y_lgd = np.clip(np.asarray(lgd_observed, dtype=np.float64), 0.0, 1.0)
        self._mean_lgd = float(np.mean(y_lgd))
        is_loss = (y_lgd > 1e-3).astype(np.int64)
        if len(np.unique(is_loss)) == 2:
            self._has_cures = True
            self._cure_clf.fit(X_defaulted, is_loss)
            loss_mask = is_loss == 1
            self._sev_reg.fit(X_defaulted[loss_mask], y_lgd[loss_mask])
        else:
            self._has_cures = False
            self._sev_reg.fit(X_defaulted, y_lgd)
        return self

    def predict(
        self,
        X: np.ndarray,
        collateral_ratio: np.ndarray | None = None,
        collateral_haircut: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (expected_lgd, recovery_probability) bounded in [0, 1]."""
        sev = np.clip(self._sev_reg.predict(X), 0.0, 1.0)
        if self._has_cures:
            p_loss = np.asarray(self._cure_clf.predict_proba(X)[:, 1], dtype=np.float64)
            p_recovery = 1.0 - p_loss
            lgd = p_loss * sev
        else:
            lgd = sev
            p_recovery = np.clip(1.0 - lgd, 0.0, 1.0)

        if collateral_ratio is not None:
            col = np.clip(np.asarray(collateral_ratio, dtype=np.float64), 0.0, 1.5)
            effective_recovery = np.clip(col * (1.0 - collateral_haircut), 0.0, 0.95)
            lgd = np.minimum(lgd, 1.0 - effective_recovery)

        return np.clip(lgd, 0.0, 1.0), np.clip(p_recovery, 0.0, 1.0)


class EADModel:
    """Exposure at Default estimator learning Credit Conversion Factors (CCF) for undrawn limits."""

    def __init__(self) -> None:
        self.name = "ccf_ead_model"
        self._scaler = StandardScaler()
        self._reg = Ridge(alpha=5.0)
        self._fitted = False

    def fit(self, X: np.ndarray, observed_ccf: np.ndarray) -> EADModel:
        Xs = self._scaler.fit_transform(X)
        self._reg.fit(Xs, np.clip(np.asarray(observed_ccf, dtype=np.float64), 0.0, 1.5))
        self._fitted = True
        return self

    def predict_ead(
        self,
        X: np.ndarray,
        drawn_balance: np.ndarray,
        credit_limit: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute EAD = Drawn + CCF * max(0, Limit - Drawn). Returns (ead, ccf)."""
        drawn = np.maximum(0.0, np.asarray(drawn_balance, dtype=np.float64))
        limit = np.maximum(drawn, np.asarray(credit_limit, dtype=np.float64))
        undrawn = np.maximum(0.0, limit - drawn)
        if self._fitted:
            ccf = np.clip(self._reg.predict(self._scaler.transform(X)), 0.0, 1.25)
        else:
            ccf = np.full(len(drawn), 0.50, dtype=np.float64)
        ead = drawn + ccf * undrawn
        return ead, ccf


class MacroScenario(BaseModel):
    name: str
    weight: float = Field(..., gt=0.0, le=1.0)
    pd_multiplier: float = Field(default=1.0, gt=0.0)
    lgd_addon: float = Field(default=0.0, ge=-0.5, le=0.5)
    ead_multiplier: float = Field(default=1.0, gt=0.0)


class ECLOutput(BaseModel):
    ifrs9_stage: Literal[1, 2, 3]
    horizon_years: int
    ecl_12m: float
    ecl_lifetime: float
    reported_ifrs9_ecl: float
    basel_irb_regulatory_capital: float
    scenario_breakdown: dict[str, float]


DEFAULT_MACRO_SCENARIOS: tuple[MacroScenario, ...] = (
    MacroScenario(name="upside", weight=0.20, pd_multiplier=0.80, lgd_addon=-0.03, ead_multiplier=0.98),
    MacroScenario(name="baseline", weight=0.55, pd_multiplier=1.00, lgd_addon=0.00, ead_multiplier=1.00),
    MacroScenario(name="adverse_recession", weight=0.25, pd_multiplier=1.65, lgd_addon=0.08, ead_multiplier=1.08),
)


class IFRS9ECLCalculator:
    """Computes IFRS 9 multi-horizon discounted scenario-weighted ECL AND separate Basel III IRB capital."""

    def __init__(self, scenarios: tuple[MacroScenario, ...] = DEFAULT_MACRO_SCENARIOS) -> None:
        total_w = sum(s.weight for s in scenarios)
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"MacroScenario weights must sum to 1.0 (got {total_w})")
        self.scenarios = scenarios

    @staticmethod
    def determine_ifrs9_stage(
        pd_pit: float,
        pd_origination: float,
        days_past_due: int = 0,
        sicr_relative_threshold: float = 2.0,
        sicr_absolute_bps: float = 0.015,
    ) -> Literal[1, 2, 3]:
        """Assign IFRS 9 impairment stage via Significant Increase in Credit Risk (SICR) triggers."""
        if days_past_due >= 90 or pd_pit >= 0.999:
            return 3
        if days_past_due >= 30:
            return 2
        if (pd_pit / max(1e-5, pd_origination) >= sicr_relative_threshold) and (
            (pd_pit - pd_origination) >= sicr_absolute_bps
        ):
            return 2
        return 1

    @staticmethod
    def basel_irb_capital(
        pd_ttc: float,
        lgd_downturn: float,
        ead: float,
        maturity_years: float = 2.5,
        asset_class: Literal["corporate", "retail_revolving"] = "retail_revolving",
    ) -> float:
        """Basel III IRB Unexpected Loss (UL) regulatory capital requirement (distinct from accounting ECL)."""
        pd_c = float(np.clip(pd_ttc, 0.0003, 0.999))
        lgd_d = float(np.clip(lgd_downturn, 0.0, 1.0))
        if asset_class == "retail_revolving":
            rho = 0.04
            m_adj = 1.0
        else:
            rho = 0.12 * (1.0 - np.exp(-50.0 * pd_c)) / (1.0 - np.exp(-50.0)) + 0.24 * (
                1.0 - (1.0 - np.exp(-50.0 * pd_c)) / (1.0 - np.exp(-50.0))
            )
            b = (0.11852 - 0.05478 * np.log(pd_c)) ** 2
            m_adj = (1.0 + (maturity_years - 2.5) * b) / (1.0 - 1.5 * b)

        ul_rate = (
            lgd_d * norm.cdf(
                (norm.ppf(pd_c) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1.0 - rho)
            )
            - lgd_d * pd_c
        ) * m_adj
        return float(max(0.0, ul_rate * ead))

    def compute_ecl(
        self,
        pd_pit_annual: float,
        pd_origination: float,
        lgd: float,
        ead: float,
        effective_interest_rate: float = 0.10,
        remaining_years: int = 3,
        days_past_due: int = 0,
        pd_ttc_annual: float | None = None,
    ) -> ECLOutput:
        stage = self.determine_ifrs9_stage(pd_pit_annual, pd_origination, days_past_due=days_past_due)
        horizon = max(1, int(remaining_years))
        ecl_12m_total = 0.0
        ecl_life_total = 0.0
        scen_breakdown: dict[str, float] = {}

        for sc in self.scenarios:
            ann_pd = float(np.clip(pd_pit_annual * sc.pd_multiplier, 1e-6, 0.999))
            sc_lgd = float(np.clip(lgd + sc.lgd_addon, 0.0, 1.0))
            sc_ead = float(max(0.0, ead * sc.ead_multiplier))

            # Marginal hazard over multi-year horizon: MPD_k = S(k-1) - S(k)
            surv = 1.0
            sc_life = 0.0
            sc_12m = 0.0
            for k in range(1, horizon + 1):
                mpd_k = surv * ann_pd
                surv *= (1.0 - ann_pd)
                disc = 1.0 / ((1.0 + effective_interest_rate) ** k)
                loss_k = mpd_k * sc_lgd * sc_ead * disc
                sc_life += loss_k
                if k == 1:
                    sc_12m = loss_k

            ecl_12m_total += sc.weight * sc_12m
            ecl_life_total += sc.weight * sc_life
            scen_breakdown[sc.name] = round(sc_12m if stage == 1 else sc_life, 2)

        reported = ecl_12m_total if stage == 1 else ecl_life_total
        reg_cap = self.basel_irb_capital(
            pd_ttc=pd_ttc_annual if pd_ttc_annual is not None else pd_pit_annual,
            lgd_downturn=min(1.0, lgd + 0.08),
            ead=ead,
            maturity_years=float(horizon),
        )

        return ECLOutput(
            ifrs9_stage=stage,
            horizon_years=1 if stage == 1 else horizon,
            ecl_12m=round(ecl_12m_total, 2),
            ecl_lifetime=round(ecl_life_total, 2),
            reported_ifrs9_ecl=round(reported, 2),
            basel_irb_regulatory_capital=round(reg_cap, 2),
            scenario_breakdown=scen_breakdown,
        )
