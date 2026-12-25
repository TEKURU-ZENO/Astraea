"""Survival Analysis & Competing-Risks Time-to-Default Models (Cox PH, Competing Risks, DeepSurv)."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def _breslow_baseline_hazard(
    durations: np.ndarray,
    events: np.ndarray,
    risk_exp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-parametric Breslow cumulative baseline hazard H_0(t)."""
    order = np.argsort(durations)
    t_s = durations[order]
    e_s = events[order]
    r_s = risk_exp[order]

    event_times = np.unique(t_s[e_s == 1])
    if len(event_times) == 0:
        return np.array([0.0]), np.array([0.0])

    cum_h0 = np.zeros(len(event_times), dtype=np.float64)
    running = 0.0
    for idx, ut in enumerate(event_times):
        d_k = float(np.sum((t_s == ut) & (e_s == 1)))
        risk_set_sum = float(np.sum(r_s[t_s >= ut]))
        if risk_set_sum > 0:
            running += d_k / risk_set_sum
        cum_h0[idx] = running
    return event_times, cum_h0


class CoxPHSurvivalModel:
    """Cox Proportional Hazards time-to-default model via statsmodels PHReg + Breslow baseline."""

    def __init__(self, alpha_l2: float = 0.1) -> None:
        self.name = "cox_proportional_hazards"
        self.alpha_l2 = alpha_l2
        self._scaler = StandardScaler()
        self._beta: np.ndarray | None = None
        self._event_times: np.ndarray = np.array([0.0])
        self._cum_h0: np.ndarray = np.array([0.0])

    def fit(self, X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> CoxPHSurvivalModel:
        from statsmodels.duration.hazard_regression import PHReg

        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0)
        t = np.asarray(durations, dtype=np.float64)
        e = np.asarray(events, dtype=np.int64)
        mod = PHReg(t, Xs, status=e, ties="breslow")
        res = mod.fit_regularized(alpha=self.alpha_l2, L1_wt=0.0) if self.alpha_l2 > 0 else mod.fit()
        self._beta = np.asarray(res.params, dtype=np.float64)

        log_risk = np.clip(Xs @ self._beta, -15.0, 15.0)
        self._event_times, self._cum_h0 = _breslow_baseline_hazard(t, e, np.exp(log_risk))
        return self

    def predict_log_hazard(self, X: np.ndarray) -> np.ndarray:
        if self._beta is None:
            raise RuntimeError("CoxPHSurvivalModel must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0)
        return np.clip(Xs @ self._beta, -15.0, 15.0)

    def predict_survival_prob(self, X: np.ndarray, horizon: float) -> np.ndarray:
        """Return S(horizon | x) = exp(-H_0(horizon) * exp(beta^T x))."""
        idx = int(np.searchsorted(self._event_times, horizon, side="right")) - 1
        h0_t = float(self._cum_h0[idx]) if idx >= 0 else 0.0
        log_r = self.predict_log_hazard(X)
        return np.clip(np.exp(-h0_t * np.exp(log_r)), 0.0, 1.0)

    def predict_cumulative_pd(self, X: np.ndarray, horizon: float) -> np.ndarray:
        return 1.0 - self.predict_survival_prob(X, horizon)


class CompetingRisksSurvivalModel:
    """Cause-specific competing-risks model separating Default (cause=1) vs Prepayment (cause=2).

    Computes the Aalen-Johansen Cumulative Incidence Function (CIF) for default:
        CIF_1(t | x) = sum_{t_k <= t} S_all(t_{k-1} | x) * h_1(t_k | x)
    """

    def __init__(self, alpha_l2: float = 0.1) -> None:
        self.name = "competing_risks_cif"
        self.default_cox = CoxPHSurvivalModel(alpha_l2=alpha_l2)
        self.prepay_cox = CoxPHSurvivalModel(alpha_l2=alpha_l2)

    def fit(
        self,
        X: np.ndarray,
        durations: np.ndarray,
        event_codes: np.ndarray,
    ) -> CompetingRisksSurvivalModel:
        """event_codes: 0=censored, 1=default, 2=prepayment/payoff."""
        codes = np.asarray(event_codes, dtype=np.int64)
        self.default_cox.fit(X, durations, (codes == 1).astype(np.int64))
        self.prepay_cox.fit(X, durations, (codes == 2).astype(np.int64))
        return self

    def predict_default_cif(self, X: np.ndarray, horizon: float) -> np.ndarray:
        """Cumulative Incidence Function of Default accounting for competing Prepayment hazard."""
        times = self.default_cox._event_times
        cum_h1 = self.default_cox._cum_h0
        valid = times <= horizon
        if not np.any(valid):
            return np.zeros(len(X), dtype=np.float64)

        t_grid = times[valid]
        dh1 = np.diff(np.concatenate([[0.0], cum_h1[valid]]))
        r1 = np.exp(self.default_cox.predict_log_hazard(X))
        r2 = np.exp(self.prepay_cox.predict_log_hazard(X))

        p_times = self.prepay_cox._event_times
        p_cum_h2 = self.prepay_cox._cum_h0
        cif = np.zeros(len(X), dtype=np.float64)
        h1_prev = 0.0
        for step_idx, t_k in enumerate(t_grid):
            p_idx = int(np.searchsorted(p_times, t_k, side="right")) - 1
            h2_prev = float(p_cum_h2[p_idx]) if p_idx >= 0 else 0.0
            s_all_prev = np.exp(-(h1_prev * r1 + h2_prev * r2))
            cif += s_all_prev * (dh1[step_idx] * r1)
            h1_prev += float(dh1[step_idx])
        return np.clip(cif, 0.0, 1.0)


class DeepSurvivalModel:
    """PyTorch DeepSurv neural survival model optimizing exact Cox Breslow partial log-likelihood."""

    def __init__(
        self,
        hidden_dim: int = 32,
        epochs: int = 35,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> None:
        self.name = "deepsurv_neural_hazard"
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._device: object | None = None
        self._event_times: np.ndarray = np.array([0.0])
        self._cum_h0: np.ndarray = np.array([0.0])

    def fit(self, X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> DeepSurvivalModel:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        t = np.asarray(durations, dtype=np.float64)
        e = np.asarray(events, dtype=np.int64)

        # Sort descending by duration so cumulative logsumexp forms exact risk sets R(t_i)
        order = np.argsort(-t, kind="mergesort")
        Xs_ord = Xs[order]
        e_ord = e[order].astype(np.float32)

        class _DeepSurvNet(nn.Module):
            def __init__(self, d_in: int, d_hid: int) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(d_in, d_hid),
                    nn.LayerNorm(d_hid),
                    nn.SiLU(),
                    nn.Dropout(0.15),
                    nn.Linear(d_hid, d_hid),
                    nn.SiLU(),
                    nn.Linear(d_hid, 1),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.clamp(self.net(x).squeeze(-1), -12.0, 12.0)

        net = _DeepSurvNet(Xs.shape[1], self.hidden_dim).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        tx = torch.from_numpy(Xs_ord).to(device)
        te = torch.from_numpy(e_ord).to(device)
        n_events = torch.clamp(te.sum(), min=1.0)

        net.train()
        for _ in range(self.epochs):
            log_h = net(tx)
            # Risk set for descending sorted times: log(sum_{j <= i} exp(log_h_j))
            log_cum_risk = torch.logcumsumexp(log_h, dim=0)
            neg_partial_ll = -torch.sum((log_h - log_cum_risk) * te) / n_events
            opt.zero_grad()
            neg_partial_ll.backward()
            opt.step()

        self._net = net
        self._device = device
        log_r = self.predict_log_hazard(X)
        self._event_times, self._cum_h0 = _breslow_baseline_hazard(t, e, np.exp(log_r))
        return self

    def predict_log_hazard(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("DeepSurvivalModel must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            tx = torch.from_numpy(Xs).to(self._device)
            out = self._net(tx).detach().cpu().numpy().astype(np.float64)  # type: ignore[operator]
        return out

    def predict_survival_prob(self, X: np.ndarray, horizon: float) -> np.ndarray:
        idx = int(np.searchsorted(self._event_times, horizon, side="right")) - 1
        h0_t = float(self._cum_h0[idx]) if idx >= 0 else 0.0
        log_r = self.predict_log_hazard(X)
        return np.clip(np.exp(-h0_t * np.exp(log_r)), 0.0, 1.0)
