# ASTRAEA Phase 6 Real-World Benchmark Report (Bayesian & Adversarial Intelligence)

**Scope:** Empirical validation of **Engine 07 — Bayesian Financial Decision Intelligence** and **Engine 06 — Adversarial Financial AI** on real-world **Taiwan Credit Default (`30,000` borrowers)** and **Elliptic Bitcoin (`203,769` nodes, real `t=43` dark-market shutdown shift)**.

- **Command:** `python -m research.experiments.real_world_phase6_bayesian_adversarial`

---

## 1. Engine 07 — Bayesian Decision Intelligence, Conformal Prediction & Selective Abstention

### Real Taiwan Credit Card Default (`30,000` Borrowers, `7,500` Entity-Disjoint Holdout)
- **Ensemble (Deep Ensemble M=5 + Variational BNN + MC Dropout + Temperature Scaling `T=1.043`):**
  - `ROC-AUC = 0.7767`, `ECE = 0.0140`, `Brier = 0.1351`
- **Split Conformal Prediction (`target = 90.0%` coverage, $\alpha = 0.10$):**
  - Empirical coverage = **`89.60%`** (`coverage_gap = 0.0040`)
- **Selective Intelligence (Risk-Coverage Evaluation):**
  - Full-coverage error rate (`100%` accepted): `18.04%`
  - Selective error rate (`80%` accepted, top-20% highest epistemic+aleatoric uncertainty routed to human review): **`13.32%`** (**`26.2%` error rate reduction**)

### Real Elliptic Bitcoin Stream (`t=35–49` Including `t=43` Shutdown Shift)
- **Adaptive Conformal Inference (ACI, $\gamma = 0.02$):** Empirical coverage = **`89.98%`** (`gap = 0.0002` against `90.0%` target).
- Logged as real-world (`is_synthetic=False`) BenchmarkEntry `run_ab048ecba88f` and promoted to `VALIDATED` in `ModelRegistry`.

---

## 2. Engine 06 — Adversarial Financial AI, Distribution Shift & Continual Adaptation

### Real Elliptic Bitcoin `t=43` Dark-Market Shutdown Distribution Shift
| Metric | Standard ERM (`alpha=1.0`) | CVaR + Group DRO (`alpha=0.35`) |
| :--- | :---: | :---: |
| **Clean OOT PR-AUC (`t=35–49`)** | 0.4354 | **0.6761** (`+24.07` pts) |
| **Post-Shutdown Shift PR-AUC (`t=43–49`)** | 0.0558 | **0.0647** (`+15.9%` rel.) |
| **Feasible Evasion PR-AUC ($\epsilon = 0.20\sigma$)** | 0.0438 | **0.0564** |

### Drift, OOD, Poisoning & Multi-Agent Red-Team Findings
1. **Automatic Shift Detection on Real `t=43` Shutdown:** `ConceptDriftMonitor` reported `max_PSI = 8.244` (`severe_shift`, `85 / 165` features drifted), and online `Page-Hinkley` fired automatically at OOT stream index `3,603`.
2. **Evasion Honesty:** While CVaR+Group DRO substantially outperforms ERM on clean and naturally shifted OOT data, a white-box $\epsilon = 0.20\sigma$ gradient evasion attack still sharply degrades neural PR-AUC (`0.6761 -> 0.0564`), motivating explicit adversarial PGD training and graph-structural invariants.
3. **Data Poisoning Scan (3% Random Label Flips on Real Taiwan Credit):** Out-of-fold loss + Mahalanobis screening recovered `28.89%` of random flips (high-confidence boundary flips are caught readily, whereas flips on inherently ambiguous 50/50 borrowers remain statistically indistinguishable from aleatoric noise).
4. **Multi-Agent Adversarial Simulator:** When red-team fraud agents shift tactics at round 5, a static defender drops to `0.1075` PR-AUC, whereas ASTRAEA's drift-monitored EWC-anchored continual defender recovers within **1 round** and achieves **`0.7697` post-shift PR-AUC**.
- Logged as real-world (`is_synthetic=False`) BenchmarkEntry `run_ce91ed6e45ae` and promoted to `VALIDATED` in `ModelRegistry`.
