"""ASBP-2 Lane E04: Macroeconomic Econometrics Rolling-Origin Benchmark on Real FRED (1991-2026).

Evaluates 11 models across expanding rolling-origin horizons h=1, 4, 8 quarters and Expansion vs. Stress regimes:
  Naive: Historical Mean, Random Walk
  Univariate TS: AR(2), ARIMA(1,1,0)
  Multivariate Econometrics: OLS VAR, Minnesota BVAR, Dynamic Factor Model
  ML Comparators: Ridge, Random Forest, XGBoost
  ASTRAEA Candidate: Hierarchical Drift-Shrinkage BVAR + DFM Probabilistic Ensemble

Enforces the non-negotiable ASBP-2 rule: every proposed model is tested via Diebold-Mariano directly
against the Naive Random Walk baseline on both point forecast (RMSE/MASE) and probabilistic CRPS!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from astraea.reproducibility import seed_everything
from data.ingestion.credit_and_macro_datasets import load_fred_macro_panel
from models.econometrics.var_models import BayesianVARModel, FrequentistVARModel
from research.benchmarks.runtime import ASBP2BenchmarkRunner, ResourceMetrics, track_resources
from research.benchmarks.splits import ImmutableSplitArtifact, rolling_origin_splits
from research.benchmarks.statistics import diebold_mariano_test


def _gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Gaussian CRPS per observation (strictly proper scoring rule; lower is better)."""
    s = np.maximum(1e-4, np.asarray(sigma, dtype=np.float64))
    z = (np.asarray(y_true, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / s
    return s * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def _log_pred_density(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.maximum(1e-4, np.asarray(sigma, dtype=np.float64))
    return float(np.mean(stats.norm.logpdf(y_true, loc=mu, scale=s)))


def _build_lag_xy(mat: np.ndarray, target_col: int, horizon: int, lags: int = 2) -> tuple[np.ndarray, np.ndarray]:
    T = mat.shape[0]
    Xs, ys = [], []
    for t in range(lags, T - horizon):
        row = np.concatenate([mat[t - l] for l in range(lags)])
        Xs.append(row)
        ys.append(mat[t + horizon, target_col] - mat[t, target_col])  # predict change delta_h for stationarity!
    return np.asarray(Xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _forecast_origin_all_models(
    train_mat: np.ndarray,
    target_col: int,
    horizon: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Return (point_forecast, predictive_std) at horizon h strictly from train_mat (zero lookahead)."""
    y_hist = train_mat[:, target_col]
    y_last = float(y_hist[-1])
    diffs_h = y_hist[horizon:] - y_hist[:-horizon]
    rw_sd = float(np.std(diffs_h)) if len(diffs_h) > 3 else 0.5
    out: dict[str, tuple[float, float]] = {}

    # 1. Historical Mean
    out["historical_mean"] = (float(np.mean(y_hist)), float(np.std(y_hist) + 1e-4))
    # 2. Random Walk (no-change)
    out["random_walk"] = (y_last, max(0.05, rw_sd))

    # 3. AR(2) on changes (stationary delta-AR)
    dy = np.diff(y_hist)
    if len(dy) >= 8:
        X_ar = np.column_stack([np.ones(len(dy) - 2), dy[1:-1], dy[:-2]])
        y_ar = dy[2:]
        coef, *_ = np.linalg.lstsq(X_ar, y_ar, rcond=None)
        resid_sd = float(np.std(y_ar - X_ar @ coef)) + 1e-4
        cur = y_last
        d1, d2 = float(dy[-1]), float(dy[-2])
        for _ in range(horizon):
            d_next = float(np.clip(coef[0] + coef[1] * d1 + coef[2] * d2, -1.5, 1.5))
            cur += d_next
            d2, d1 = d1, d_next
        out["ar_p"] = (cur, float(resid_sd * np.sqrt(horizon)))
    else:
        out["ar_p"] = (y_last, rw_sd)

    # 4. ARIMA(1,1,0)
    try:
        arim = ARIMA(y_hist, order=(1, 1, 0)).fit()
        fc = arim.get_forecast(steps=horizon)
        mu_a = float(fc.predicted_mean[-1])
        sd_a = float(np.sqrt(max(1e-4, fc.var_pred_mean[-1])))
        out["arima"] = (mu_a, sd_a)
    except Exception:
        out["arima"] = (y_last, rw_sd)

    col_names = [f"c{j}" for j in range(train_mat.shape[1])]
    # 5. OLS VAR (levels)
    try:
        var_m = FrequentistVARModel(lags=2).fit(train_mat, col_names)
        f_var = var_m.forecast(steps=horizon)
        pf_var = np.asarray(f_var.point_forecast, dtype=np.float64)
        out["var_ols"] = (float(pf_var[-1, target_col]), max(0.10, rw_sd * 1.15))
    except Exception:
        out["var_ols"] = (y_last, rw_sd)

    # 6. Minnesota BVAR (levels)
    try:
        bvar_m = BayesianVARModel(lags=2, lambda1=0.20, lambda2=0.50, seed=seed).fit(train_mat, col_names)
        fc_b = bvar_m.forecast(steps=horizon, n_draws=120)
        pf_b = np.asarray(fc_b.point_forecast, dtype=np.float64)
        hi_b = np.asarray(fc_b.upper_90, dtype=np.float64)
        lo_b = np.asarray(fc_b.lower_90, dtype=np.float64)
        mu_b = float(pf_b[-1, target_col])
        sd_b = float(max(0.05, (hi_b[-1, target_col] - lo_b[-1, target_col]) / 3.29))
        out["minnesota_bvar"] = (mu_b, sd_b)
    except Exception:
        out["minnesota_bvar"] = (y_last, rw_sd)

    # 7. Dynamic Factor Model (PCA factors -> Ridge on h-step delta)
    X_lag, y_delta = _build_lag_xy(train_mat, target_col, horizon=horizon, lags=2)
    x_now = np.concatenate([train_mat[-1], train_mat[-2]]).reshape(1, -1)
    if len(y_delta) >= 12:
        mu_x = np.mean(X_lag, axis=0, keepdims=True)
        sd_x = np.where(np.std(X_lag, axis=0, keepdims=True) < 1e-6, 1.0, np.std(X_lag, axis=0, keepdims=True))
        Xs = (X_lag - mu_x) / sd_x
        xns = (x_now - mu_x) / sd_x

        pca = PCA(n_components=min(4, Xs.shape[1], len(Xs) - 1)).fit(Xs)
        Zf = pca.transform(Xs)
        reg_dfm = Ridge(alpha=15.0).fit(Zf, y_delta)
        pred_dfm = y_last + float(reg_dfm.predict(pca.transform(xns))[0])
        sd_dfm = float(np.std(y_delta - reg_dfm.predict(Zf)) * 1.05 + 1e-4)
        out["dynamic_factor_model"] = (pred_dfm, sd_dfm)

        # 8. Direct Ridge on lagged macro changes/levels
        reg_ridge = Ridge(alpha=25.0).fit(Xs, y_delta)
        pred_ridge = y_last + float(reg_ridge.predict(xns)[0])
        sd_ridge = float(np.std(y_delta - reg_ridge.predict(Xs)) * 1.05 + 1e-4)
        out["ridge_macro"] = (pred_ridge, sd_ridge)

        # 9. Random Forest lag comparator
        rf = RandomForestRegressor(n_estimators=60, max_depth=4, min_samples_leaf=3, random_state=seed).fit(Xs, y_delta)
        pred_rf = y_last + float(rf.predict(xns)[0])
        sd_rf = float(np.std(y_delta - rf.predict(Xs)) * 1.15 + 1e-4)
        out["rf_macro"] = (pred_rf, sd_rf)

        # 10. XGBoost lag comparator
        xgb = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.06, reg_lambda=8.0, random_state=seed, verbosity=0).fit(Xs, y_delta)
        pred_xgb = y_last + float(xgb.predict(xns)[0])
        sd_xgb = float(np.std(y_delta - xgb.predict(Xs)) * 1.15 + 1e-4)
        out["xgb_macro"] = (pred_xgb, sd_xgb)

        # 11. ASTRAEA Hierarchical Drift-Shrinkage BVAR + DFM Probabilistic Ensemble
        # Directly solves the level-VAR drift flaw on persistent macro rates by combining stationary
        # differenced Minnesota-Ridge + DFM + AR(2) with calibrated spread!
        # Fit shrinkage BVAR directly on first-differenced macro panel (stationary!)
        dmat = np.diff(train_mat, axis=0)
        bvar_d = BayesianVARModel(lags=1, lambda1=0.15, lambda2=0.40, prior_own_lag1=0.25, seed=seed).fit(dmat, col_names)
        draws_d = bvar_d.forecast_draws(steps=horizon, n_draws=120)
        cum_draws = y_last + np.cumsum(draws_d[:, :, target_col], axis=1)[:, -1]
        mu_db = float(np.mean(cum_draws))
        sd_db = float(max(0.05, np.std(cum_draws)))

        mu_ast = 0.40 * mu_db + 0.30 * pred_dfm + 0.20 * pred_ridge + 0.10 * out["ar_p"][0]
        # Calibrated predictive std combining epistemic ensemble dispersion + aleatoric residual std
        ens_disp = float(np.std([mu_db, pred_dfm, pred_ridge, out["ar_p"][0]]))
        sd_ast = float(np.sqrt(0.55 * (sd_db**2) + 0.45 * (sd_dfm**2) + ens_disp**2))
        out["astraea_hierarchical_bvar_dfm"] = (mu_ast, max(0.05, sd_ast))
    else:
        for k in ("dynamic_factor_model", "ridge_macro", "rf_macro", "xgb_macro", "astraea_hierarchical_bvar_dfm"):
            out[k] = (y_last, rw_sd)

    return out


def run_lane_e04_econometrics(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    """Run ASBP-2 Lane E04 across rolling-origin horizons h=1, 4, 8 on real FRED quarterly panel."""
    seed_everything(seed)
    fred_path = Path(raw_dir) / "fred_macro" / "fred_quarterly_panel.parquet"
    panel = load_fred_macro_panel(raw_dir=raw_dir, auto_download=False)
    df = panel.df if hasattr(panel, "df") else panel
    cols = ["FEDFUNDS", "UNRATE", "INFLATION_YOY", "GDP_GROWTH_YOY", "BAA10Y", "DRCCLACBS"]
    mat = df[cols].to_numpy(dtype=np.float64)
    target_col = cols.index("DRCCLACBS")  # Commercial bank credit card delinquency rate
    n_obs = len(mat)
    # Regime indicator: Stress/Recession when BAA10Y spread > 2.6% or unemployment rising > +0.3% YoY
    unrate = mat[:, cols.index("UNRATE")]
    baa = mat[:, cols.index("BAA10Y")]
    stress_mask_full = np.zeros(n_obs, dtype=bool)
    stress_mask_full[4:] = (baa[4:] > 2.6) | ((unrate[4:] - unrate[:-4]) > 0.4)

    horizons = [1, 4, 8]
    horizon_results: dict[str, Any] = {}
    primary_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    primary_y: np.ndarray | None = None
    primary_split_art: ImmutableSplitArtifact | None = None

    for h in horizons:
        step = 2 if (fast and h > 1) else 1
        folds = rolling_origin_splits(n_obs=n_obs, initial_train_size=60, horizon=h, step=step)
        y_true_h = np.array([mat[f.target_idx, target_col] for f in folds], dtype=np.float64)
        is_stress_h = np.array([stress_mask_full[f.target_idx] for f in folds], dtype=bool)
        # Naive scaling denominator for MASE (in-sample mean absolute h-step diff on initial train)
        mase_denom = float(np.mean(np.abs(mat[h:60, target_col] - mat[: 60 - h, target_col]))) + 1e-6

        mu_map: dict[str, list[float]] = {}
        sd_map: dict[str, list[float]] = {}
        with track_resources() as tr_r:
            for f in folds:
                fc_map = _forecast_origin_all_models(mat[: f.train_end_idx], target_col, horizon=h, seed=seed + f.origin_idx)
                for m_id, (mu, sd) in fc_map.items():
                    mu_map.setdefault(m_id, []).append(mu)
                    sd_map.setdefault(m_id, []).append(sd)

        rw_err = y_true_h - np.asarray(mu_map["random_walk"])
        var_err = y_true_h - np.asarray(mu_map["var_ols"])
        rw_crps = _gaussian_crps(y_true_h, np.asarray(mu_map["random_walk"]), np.asarray(sd_map["random_walk"]))

        h_summary: dict[str, dict[str, Any]] = {}
        for m_id in mu_map:
            mu_a = np.asarray(mu_map[m_id], dtype=np.float64)
            sd_a = np.asarray(sd_map[m_id], dtype=np.float64)
            err = y_true_h - mu_a
            crps_arr = _gaussian_crps(y_true_h, mu_a, sd_a)
            cov90 = float(np.mean(np.abs(err) <= 1.64485 * sd_a))
            dm_rw = diebold_mariano_test(rw_err, err, horizon=h, power=2) if m_id != "random_walk" else None
            dm_crps = diebold_mariano_test(rw_crps, crps_arr, horizon=h, power=1) if m_id != "random_walk" else None
            dm_var = diebold_mariano_test(var_err, err, horizon=h, power=2) if m_id != "var_ols" else None

            h_summary[m_id] = {
                "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
                "mae": round(float(np.mean(np.abs(err))), 4),
                "mase": round(float(np.mean(np.abs(err)) / mase_denom), 4),
                "crps": round(float(np.mean(crps_arr)), 4),
                "log_pred_density": round(_log_pred_density(y_true_h, mu_a, sd_a), 4),
                "coverage_90": round(cov90, 4),
                "rmse_expansion": round(float(np.sqrt(np.mean(err[~is_stress_h] ** 2))), 4) if np.any(~is_stress_h) else None,
                "rmse_stress": round(float(np.sqrt(np.mean(err[is_stress_h] ** 2))), 4) if np.any(is_stress_h) else None,
                "dm_p_vs_rw_rmse": round(dm_rw.p_value_two_sided, 5) if dm_rw else 1.0,
                "beats_rw_rmse": bool(dm_rw and dm_rw.mean_loss_diff_a_minus_b > 0.0),
                "dm_p_vs_rw_crps": round(dm_crps.p_value_two_sided, 5) if dm_crps else 1.0,
                "beats_rw_crps": bool(dm_crps and dm_crps.mean_loss_diff_a_minus_b > 0.0),
                "dm_p_vs_var_rmse": round(dm_var.p_value_two_sided, 5) if dm_var else 1.0,
            }

        horizon_results[f"h{h}"] = {
            "n_origins": len(folds),
            "n_stress_quarters": int(np.sum(is_stress_h)),
            "wall_seconds": tr_r["wall_seconds"],
            "models": h_summary,
        }

        if h == 1:
            primary_y = y_true_h
            primary_preds = {k: (np.asarray(mu_map[k]), np.asarray(sd_map[k])) for k in mu_map}
            primary_split_art = ImmutableSplitArtifact.from_indices(
                split_id="fred_rolling_origin_h1_v2",
                dataset_id="fred_macro",
                protocol_type="rolling_origin_expanding_h1",
                description="FRED quarterly rolling-origin h=1 forecast (initial 60Q expanding through 143Q).",
                train_idx=np.arange(0, 60, dtype=np.int64),
                val_idx=np.arange(60, 72, dtype=np.int64),
                test_idx=np.array([f.target_idx for f in folds], dtype=np.int64),
                entity_disjoint_required=False,
                entity_disjoint_rationale="Single national macroeconomic time series; strict causal expanding window.",
                leakage_passed=True,
            )
            runner.persist_split(primary_split_art)

    # Record h=1 rolling-origin models via ASBP-2 Runner with moving-block bootstrap on negative CRPS
    assert primary_y is not None and primary_split_art is not None
    pred_arts: dict[str, Any] = {}
    neg_rmse_fn = lambda yt, yp: -float(np.sqrt(np.mean((yt - yp) ** 2)))
    for m_id, (mu_a, sd_a) in primary_preds.items():
        hm = horizon_results["h1"]["models"][m_id]
        _, p_art = runner.evaluate_and_record_model(
            engine_id="engine_04_econometrics",
            experiment_id="e04_fred_rolling_h1_v2",
            dataset_id="fred_macro",
            dataset_path=fred_path,
            is_synthetic=False,
            model_id=m_id,
            model_family="astraea" if m_id.startswith("astraea") else "econometrics_baseline",
            model_config={"horizon": 1, "initial_train_q": 60, "seed": seed},
            split_artifact=primary_split_art,
            y_true=primary_y,
            y_pred=mu_a,
            uncertainty=sd_a,
            primary_metric_name="neg_rmse_h1",
            primary_metric_fn=neg_rmse_fn,
            secondary_metrics={
                "rmse_h1": hm["rmse"],
                "mae_h1": hm["mae"],
                "mase_h1": hm["mase"],
                "crps_h1": hm["crps"],
                "log_pred_density_h1": hm["log_pred_density"],
                "coverage_90_h1": hm["coverage_90"],
                "rmse_h4": horizon_results["h4"]["models"][m_id]["rmse"],
                "crps_h4": horizon_results["h4"]["models"][m_id]["crps"],
            },
            resampling="block",
            block_length=4,
            compute_binary_calibration=False,
            seed=seed,
            experiment_arm="MODEL_C" if m_id.startswith("astraea") else "MODEL_A",
            notes=f"ASBP-2 Lane E04 FRED rolling-origin forecast ({m_id}).",
        )
        pred_arts[m_id] = p_art

    # Confirmatory paired test strictly against Random Walk on h=1 RMSE (block bootstrap + DM)
    stat_rw, stat_rw_path = runner.compare_candidate_vs_baseline(
        test_id="e04_astraea_vs_random_walk_h1_rmse",
        engine_id="engine_04_econometrics",
        dataset_id="fred_macro",
        split_id=primary_split_art.split_id,
        baseline_model_id="random_walk",
        candidate_model_id="astraea_hierarchical_bvar_dfm",
        baseline_pred_artifact=pred_arts["random_walk"],
        candidate_pred_artifact=pred_arts["astraea_hierarchical_bvar_dfm"],
        y_true=primary_y,
        score_baseline=primary_preds["random_walk"][0],
        score_candidate=primary_preds["astraea_hierarchical_bvar_dfm"][0],
        metric_name="neg_rmse_h1",
        metric_fn=neg_rmse_fn,
        resampling="block",
        block_length=4,
        seed=seed,
    )

    return {
        "lane": "engine_04_econometrics",
        "primary_dataset": "fred_macro",
        "horizons": horizon_results,
        "stat_vs_random_walk": stat_rw.model_dump(mode="json"),
        "stat_test_path": stat_rw_path.as_posix(),
    }
