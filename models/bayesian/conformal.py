"""Split Conformal Prediction and Adaptive Conformal Inference (ACI) under temporal shift."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class ConformalEvaluationReport(BaseModel):
    method: str
    target_coverage: float
    empirical_coverage: float
    coverage_gap: float
    abstention_rate: float
    singleton_rate: float
    singleton_accuracy: float


class SplitConformalBinaryClassifier:
    """Distribution-free Split Conformal Prediction for binary financial risk classification.

    Using calibration nonconformity score s(x, y) = 1 - p(y | x), forms prediction sets:
      C_alpha(x) = { y in {0, 1} : 1 - p(y | x) <= q_hat }
    Guarantees P(Y_{n+1} in C_alpha(X_{n+1})) >= 1 - alpha under exchangeability.
    Prediction sets of size 2 ({0, 1}) or 0 (empty) explicitly signal abstention / human review.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q_hat: float | None = None

    def calibrate(self, y_cal: np.ndarray, p_cal: np.ndarray) -> SplitConformalBinaryClassifier:
        yc = np.asarray(y_cal, dtype=np.int64)
        pc = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        n = len(yc)
        if n < 5:
            raise ValueError("At least 5 calibration samples required.")
        # Nonconformity score for true class: 1 - p(y_true | x)
        p_true = np.where(yc == 1, pc, 1.0 - pc)
        scores = 1.0 - p_true
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha)) / n))
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, p_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return boolean inclusion matrix of shape (N, 2) for classes [0, 1] and set sizes (N,)."""
        if self.q_hat is None:
            raise RuntimeError("SplitConformalBinaryClassifier must be calibrated first.")
        pt = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        inc0 = (1.0 - (1.0 - pt)) <= self.q_hat  # score(0) = pt <= q_hat
        inc1 = (1.0 - pt) <= self.q_hat  # score(1) = 1 - pt <= q_hat
        sets = np.column_stack([inc0, inc1])
        sizes = sets.sum(axis=1)
        return sets, sizes

    def evaluate(self, y_test: np.ndarray, p_test: np.ndarray) -> ConformalEvaluationReport:
        yt = np.asarray(y_test, dtype=np.int64)
        sets, sizes = self.predict_sets(p_test)
        covered = sets[np.arange(len(yt)), yt]
        emp_cov = float(np.mean(covered))
        singleton = sizes == 1
        sing_acc = float(np.mean(covered[singleton])) if np.any(singleton) else 1.0
        return ConformalEvaluationReport(
            method="split_conformal",
            target_coverage=1.0 - self.alpha,
            empirical_coverage=emp_cov,
            coverage_gap=abs(emp_cov - (1.0 - self.alpha)),
            abstention_rate=float(np.mean(sizes != 1)),
            singleton_rate=float(np.mean(singleton)),
            singleton_accuracy=sing_acc,
        )


class AdaptiveConformalInference:
    """Gibbs & Candes (2021) Adaptive Conformal Inference (ACI) for non-stationary temporal streams.

    Dynamically adapts effective miscoverage level:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 0, 1)
    maintaining long-run target coverage (1 - alpha_target) even under abrupt distribution shifts
    (such as Elliptic Bitcoin's t=43 dark-market shutdown).
    """

    def __init__(self, alpha_target: float = 0.10, gamma: float = 0.02, window_size: int = 500) -> None:
        self.alpha_target = alpha_target
        self.gamma = gamma
        self.window_size = window_size

    def run_online(
        self,
        y_cal_init: np.ndarray,
        p_cal_init: np.ndarray,
        y_stream: np.ndarray,
        p_stream: np.ndarray,
    ) -> tuple[ConformalEvaluationReport, np.ndarray]:
        """Run online ACI over chronological stream; returns evaluation report & alpha_t trajectory."""
        yc = np.asarray(y_cal_init, dtype=np.int64)
        pc = np.clip(np.asarray(p_cal_init, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        init_scores = list(1.0 - np.where(yc == 1, pc, 1.0 - pc))[-self.window_size :]

        ys = np.asarray(y_stream, dtype=np.int64)
        ps = np.clip(np.asarray(p_stream, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        n = len(ys)

        alpha_t = self.alpha_target
        alpha_traj = np.zeros(n, dtype=np.float64)
        covered = np.zeros(n, dtype=bool)
        sizes = np.zeros(n, dtype=np.int64)

        for t in range(n):
            alpha_traj[t] = alpha_t
            if alpha_t <= 0.0:
                q_t = 1.0
            elif alpha_t >= 1.0:
                q_t = 0.0
            else:
                q_t = float(np.quantile(init_scores, min(1.0, max(0.0, 1.0 - alpha_t))))

            pt = float(ps[t])
            inc0 = pt <= q_t
            inc1 = (1.0 - pt) <= q_t
            sizes[t] = int(inc0) + int(inc1)
            is_cov = inc1 if ys[t] == 1 else inc0
            covered[t] = is_cov
            err_t = 0.0 if is_cov else 1.0

            # Online ACI update + rolling nonconformity window update
            alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha_target - err_t), 0.0, 1.0))
            true_score = (1.0 - pt) if ys[t] == 1 else pt
            init_scores.append(true_score)
            if len(init_scores) > self.window_size:
                init_scores.pop(0)

        emp_cov = float(np.mean(covered))
        singleton = sizes == 1
        sing_acc = float(np.mean(covered[singleton])) if np.any(singleton) else 1.0
        report = ConformalEvaluationReport(
            method=f"adaptive_conformal_inference(gamma={self.gamma})",
            target_coverage=1.0 - self.alpha_target,
            empirical_coverage=emp_cov,
            coverage_gap=abs(emp_cov - (1.0 - self.alpha_target)),
            abstention_rate=float(np.mean(sizes != 1)),
            singleton_rate=float(np.mean(singleton)),
            singleton_accuracy=sing_acc,
        )
        return report, alpha_traj
