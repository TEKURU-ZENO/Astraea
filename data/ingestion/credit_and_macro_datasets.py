"""Real-world Credit Risk (Taiwan Credit Default 30k panel) & Federal Reserve FRED Macro loaders."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw")

FRED_SERIES_CODES: dict[str, str] = {
    "FEDFUNDS": "Federal Funds Effective Rate (%)",
    "UNRATE": "US Unemployment Rate (%)",
    "CPIAUCSL": "Consumer Price Index (All Urban)",
    "GDPC1": "Real GDP (Billions Chained 2017 Dollars)",
    "BAA10Y": "Moody's Baa Corporate Bond Spread over 10Y Treasury (%)",
    "DRCCLACBS": "Commercial Bank Credit Card Loan Delinquency Rate (%)",
    "DRALACBN": "Commercial Bank All Loans Delinquency Rate (%)",
    "CORCCACBS": "Commercial Bank Credit Card Charge-Off Rate (%)",
}


@dataclass
class RealCreditPanelDataset:
    """Real Taiwan Credit Card Default dataset (30,000 borrowers, 6-month longitudinal panel)."""

    dataset_id: str
    X: np.ndarray
    y_default: np.ndarray
    feature_names: tuple[str, ...]
    credit_limits: np.ndarray
    drawn_balances: np.ndarray
    delinquency_panel: np.ndarray  # (N, 6) discrete states [0=Current, 1=1M_DPD, 2=2M_DPD, 3=3M+_Default]
    survival_durations: np.ndarray  # months (1..6)
    survival_events: np.ndarray  # 0=censored, 1=severe_delinquency/default, 2=full_payoff_exit


def load_taiwan_credit_default(
    raw_dir: Path = DEFAULT_RAW_DIR,
    auto_download: bool = True,
) -> RealCreditPanelDataset:
    """Load real UCI/OpenML Default of Credit Card Clients (Taiwan, 30,000 borrowers).

    Auto-downloads from OpenML (data_id=42477) and caches to `data/raw/taiwan_credit/taiwan_credit.parquet`.
    """
    t_dir = Path(raw_dir) / "taiwan_credit"
    t_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = t_dir / "taiwan_credit.parquet"
    csv_path = t_dir / "taiwan_credit.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    elif auto_download:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=42477, as_frame=True, parser="auto", data_home=str(t_dir))
        df = bunch.frame.copy()
        if "y" not in df.columns and bunch.target is not None:
            df["y"] = bunch.target
        df.to_parquet(parquet_path, index=False)
    else:
        raise FileNotFoundError(
            f"Taiwan Credit dataset not found in {t_dir}. Pass auto_download=True or supply taiwan_credit.csv."
        )

    # OpenML 42477 uses columns x1..x23 + y (matching UCI schema: x1=LIMIT_BAL, x2=SEX, x3=EDU,
    # x4=MARRIAGE, x5=AGE, x6..x11=PAY_0..PAY_6, x12..x17=BILL_AMT1..6, x18..x23=PAY_AMT1..6)
    cols_lower = {c.lower(): c for c in df.columns}
    if "x1" in cols_lower and "x6" in cols_lower:
        rename_map = {
            cols_lower["x1"]: "LIMIT_BAL",
            cols_lower["x2"]: "SEX",
            cols_lower["x3"]: "EDUCATION",
            cols_lower["x4"]: "MARRIAGE",
            cols_lower["x5"]: "AGE",
            cols_lower["x6"]: "PAY_0",
            cols_lower["x7"]: "PAY_2",
            cols_lower["x8"]: "PAY_3",
            cols_lower["x9"]: "PAY_4",
            cols_lower["x10"]: "PAY_5",
            cols_lower["x11"]: "PAY_6",
            cols_lower["x12"]: "BILL_AMT1",
            cols_lower["x13"]: "BILL_AMT2",
            cols_lower["x14"]: "BILL_AMT3",
            cols_lower["x15"]: "BILL_AMT4",
            cols_lower["x16"]: "BILL_AMT5",
            cols_lower["x17"]: "BILL_AMT6",
            cols_lower["x18"]: "PAY_AMT1",
            cols_lower["x19"]: "PAY_AMT2",
            cols_lower["x20"]: "PAY_AMT3",
            cols_lower["x21"]: "PAY_AMT4",
            cols_lower["x22"]: "PAY_AMT5",
            cols_lower["x23"]: "PAY_AMT6",
        }
        df = df.rename(columns=rename_map)

    target_col = next(
        (c for c in ("y", "default.payment.next.month", "default", "class") if c in df.columns),
        df.columns[-1],
    )
    y = pd.to_numeric(df[target_col].astype(str).str.strip("'\""), errors="coerce").fillna(0).astype(np.int64).to_numpy()

    pay_cols_chrono = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]  # oldest -> newest
    bill_cols_chrono = ["BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"]
    pamt_cols_chrono = ["PAY_AMT6", "PAY_AMT5", "PAY_AMT4", "PAY_AMT3", "PAY_AMT2", "PAY_AMT1"]

    for c in ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + pay_cols_chrono + bill_cols_chrono + pamt_cols_chrono:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float64)

    limits = np.maximum(1.0, df["LIMIT_BAL"].to_numpy(dtype=np.float64))
    bills = df[bill_cols_chrono].to_numpy(dtype=np.float64)
    pamts = df[pamt_cols_chrono].to_numpy(dtype=np.float64)
    pays = df[pay_cols_chrono].to_numpy(dtype=np.float64)

    # Quantitative credit features (utilization, payment coverage, delinquency trajectory)
    util_latest = np.clip(bills[:, -1] / limits, -0.5, 2.5)
    util_mean_6m = np.clip(np.mean(bills, axis=1) / limits, -0.5, 2.5)
    util_trend = util_latest - np.clip(bills[:, 0] / limits, -0.5, 2.5)
    pay_ratio_latest = np.clip(pamts[:, -1] / (np.maximum(0.0, bills[:, -2]) + 100.0), 0.0, 3.0)
    pay_ratio_mean = np.clip(np.mean(pamts, axis=1) / (np.mean(np.maximum(0.0, bills), axis=1) + 100.0), 0.0, 3.0)
    max_dpd = np.max(pays, axis=1)
    months_delinq = np.sum(pays >= 1, axis=1).astype(np.float64)
    delinq_accel = pays[:, -1] - pays[:, 0]
    log_limit = np.log1p(limits)
    log_bill_latest = np.log1p(np.maximum(0.0, bills[:, -1]))
    log_pay_latest = np.log1p(np.maximum(0.0, pamts[:, -1]))

    X = np.column_stack(
        [
            log_limit,
            df["AGE"].to_numpy(),
            df["EDUCATION"].to_numpy(),
            df["MARRIAGE"].to_numpy(),
            pays[:, -1],
            pays[:, -2],
            pays[:, -3],
            max_dpd,
            months_delinq,
            delinq_accel,
            util_latest,
            util_mean_6m,
            util_trend,
            pay_ratio_latest,
            pay_ratio_mean,
            log_bill_latest,
            log_pay_latest,
        ]
    )
    feature_names = (
        "log_credit_limit",
        "age",
        "education",
        "marriage",
        "pay_status_m0",
        "pay_status_m1",
        "pay_status_m2",
        "max_dpd_6m",
        "months_delinquent_6m",
        "delinquency_acceleration_6m",
        "utilization_latest",
        "utilization_mean_6m",
        "utilization_trend_6m",
        "payment_to_bill_latest",
        "payment_to_bill_mean_6m",
        "log_bill_latest",
        "log_payment_latest",
    )

    # Discretize 6-month delinquency panel into 4 credit rating states: 0=Current, 1=1M, 2=2M, 3=3M+/Default
    panel = np.zeros_like(pays, dtype=np.int64)
    panel[pays == 1] = 1
    panel[pays == 2] = 2
    panel[pays >= 3] = 3

    # Construct longitudinal time-to-event survival & competing-risks cohort over the 6-month window:
    # Event 1 = first month reaching 2M+ severe delinquency (or observed next-month default at month 6)
    # Event 2 = full paydown exit (bill <= 0 after positive balance without delinquency)
    # Event 0 = right-censored at month 6
    n = len(y)
    durations = np.full(n, 6.0, dtype=np.float64)
    events = np.zeros(n, dtype=np.int64)
    for i in range(n):
        hit_default = np.where(pays[i] >= 2)[0]
        if len(hit_default) > 0:
            durations[i] = float(hit_default[0] + 1)
            events[i] = 1
        elif y[i] == 1:
            durations[i] = 6.0
            events[i] = 1
        else:
            # Check competing event: full balance paydown exit after having carried a balance
            if bills[i, 0] > 500.0:
                paid_off = np.where(bills[i, 1:] <= 0.0)[0]
                if len(paid_off) > 0:
                    durations[i] = float(paid_off[0] + 2)
                    events[i] = 2

    return RealCreditPanelDataset(
        dataset_id="taiwan_credit_default",
        X=X,
        y_default=y,
        feature_names=feature_names,
        credit_limits=limits,
        drawn_balances=np.maximum(0.0, bills[:, -1]),
        delinquency_panel=panel,
        survival_durations=durations,
        survival_events=events,
    )


def _download_fred_series_csv(series_id: str, cache_dir: Path) -> pd.Series:
    import time

    csv_path = cache_dir / f"{series_id}.csv"
    if not csv_path.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/csv,*/*;q=0.8",
        }
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    csv_path.write_bytes(resp.read())
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise last_err
        time.sleep(0.4)

    df = pd.read_csv(csv_path)
    date_col = df.columns[0]
    val_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    s = df.dropna(subset=[date_col]).set_index(date_col)[val_col].rename(series_id)
    return s


def load_fred_macro_panel(
    raw_dir: Path = DEFAULT_RAW_DIR,
    auto_download: bool = True,
    start_date: str = "1991-01-01",
) -> pd.DataFrame:
    """Load real quarterly Federal Reserve FRED macroeconomic & bank delinquency panel (1991-present).

    Returns a clean quarterly DataFrame with columns:
      FEDFUNDS, UNRATE, INFLATION_YOY, GDP_GROWTH_YOY, BAA10Y, DRCCLACBS, DRALACBN, CORCCACBS
    """
    fred_dir = Path(raw_dir) / "fred_macro"
    fred_dir.mkdir(parents=True, exist_ok=True)
    panel_path = fred_dir / "fred_quarterly_panel.parquet"

    if panel_path.exists():
        return pd.read_parquet(panel_path)

    if not auto_download:
        raise FileNotFoundError(
            f"FRED macro panel not cached at {panel_path}. Pass auto_download=True to download public CSVs."
        )

    quarterly_cols: dict[str, pd.Series] = {}
    for code in FRED_SERIES_CODES:
        s = _download_fred_series_csv(code, fred_dir)
        # Resample to quarter-end mean so monthly/daily/quarterly series align strictly on calendar quarters
        q = s.resample("QE").mean()
        quarterly_cols[code] = q

    raw_q = pd.DataFrame(quarterly_cols)
    # Transform level indices CPIAUCSL and GDPC1 into stationary YoY % growth rates
    raw_q["INFLATION_YOY"] = raw_q["CPIAUCSL"].pct_change(4, fill_method=None) * 100.0
    raw_q["GDP_GROWTH_YOY"] = raw_q["GDPC1"].pct_change(4, fill_method=None) * 100.0

    keep_cols = [
        "FEDFUNDS",
        "UNRATE",
        "INFLATION_YOY",
        "GDP_GROWTH_YOY",
        "BAA10Y",
        "DRCCLACBS",
        "DRALACBN",
        "CORCCACBS",
    ]
    panel = raw_q.loc[raw_q.index >= pd.Timestamp(start_date), keep_cols].dropna().copy()
    panel.to_parquet(panel_path)
    return panel
