# ASTRAEA Phase 9 Real-World Benchmark Report — Decision Optimization (E09) & Financial Digital Twin (E12)

**Scope:** Empirical validation of **RQ4 (Paper 5)** via **Engine 09 — Intelligent Investigation & Decision Optimization** on real-world **ULB European Credit Card Fraud (`68,236` chronological OOT transactions)** and controlled counterfactual laboratory verification via **Engine 12 — Financial Digital Twin**.

- **Command:** `python -m research.experiments.real_world_phase9_decision_sim`
- **Logged BenchmarkEntries:** Engine 09 (`run_3eee63476db5`, `is_synthetic=False`, validated in `ModelRegistry`), Engine 12 (`run_0775a2432713`, `is_synthetic=True`, explicitly tagged synthetic digital twin).

---

## 1. Experiment 9A — Budget-Constrained Investigation Optimization on Real ULB ECC Fraud

- **Setting:** `68,236` chronological OOT real transactions (`89` frauds totaling `\$9,401.02` exposure), investigation cost = `\$25/case`, false-positive customer friction = `\$15/case`, recovery efficiency = `85%`, upstream probabilities from isotonic-calibrated XGBoost (`ECE = 0.0001`) with epistemic disagreement `|p_xgb - p_gbdt|`.

| Investigator Budget | **ASTRAEA MILP Expected Utility** | Greedy Score-Only Top-K | Static Threshold 0.5 | **MILP Net Gain vs. Score-Only** |
| :--- | :---: | :---: | :---: | :---: |
| **\$1,000** (max 40 cases) | **\$3,935.67** (Saved \$4,550.67, **7.58x yield**, N=24) | \$3,433.72 | \$3,588.69 | **`+\$501.95`** |
| **\$2,500** (max 100 cases) | **\$3,935.67** (Saved \$4,550.67, **7.58x yield**, N=24) | \$2,472.97 | \$2,691.14 | **`+\$1,462.70`** |
| **\$5,000** (max 200 cases) | **\$3,935.67** (Saved \$4,550.67, **7.58x yield**, N=24) | **-\$1,019.45** | \$2,691.14 | **`+\$4,955.12`** |

### Online Sequential Policies (10 Chronological OOT Waves, \$2,500 Total Budget)
- **Primal-Dual Constrained RL:** **`\$3,059.38` net utility** (`\$5,449.38` real fraud prevented) — outperforming both Static 0.5 (`\$2,691.14`) and Greedy Score-Only (`\$2,472.97`) while dynamically adapting Lagrangian shadow prices online.
- **Cold-Start LinUCB Contextual Bandit:** `-\$737.65` net utility (`\$2.35` prevented) — demonstrating that cold-start linear UCB exploration is inefficient on ultra-rare (`0.13%`) fraud streams without calibrated prior warm-starting.

### Key Scientific Finding (Calibration–Decision Coupling)
An ablation comparing **uncalibrated mixed probabilities** (`0.75*xgb + 0.25*balanced_gbdt` -> MILP Net Utility `\$1,445.00` at `B=\$2,500`) against **strictly isotonic-calibrated probabilities** (`p_xgb` -> **`\$3,935.67`**) revealed a **`+\$2,490.67` (+172%) net utility jump** purely from proper probability calibration—proving that Engine 07 calibration is an essential prerequisite for Engine 09 expected-utility decision making.

---

## 2. Experiment 9B — Financial Digital Twin (Engine 12) Ground-Truth Counterfactual Validation

- **Scope Disclaimer:** Controlled multi-agent synthetic laboratory (`300` borrowers, `40` businesses, `5` interbank-linked banks, `6` adaptive fraudsters, `16` timesteps) for ground-truth policy & macro-shock experimentation—not a claim of reproducing the real economy.
- **Paired Seed Determinism:** `100%` verified across identical replays (`replay_determinism_verified = True`).
- **Counterfactual Severe Recession Shock (`+3.0%` policy rate, `+3.5%` unemployment, `-22%` demand):**
  - Ground-truth causal ATE on borrower default rate: **`+1.67%`**
  - Ground-truth causal ATE on total credit losses: **`+\$216,084`**
- **Policy Comparison Inside Digital Twin (Evolving Fraudsters):**
  - **MILP Expected Utility vs. Greedy Score-Only:** **`+\$556,916` net utility gain** over 16 steps while actively forcing adaptive fraudsters through multiple tactic shifts.
