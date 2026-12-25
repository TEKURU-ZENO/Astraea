# ASTRAEA Phase 7 Real-World Benchmark Report — AFFM Research Prototype v1

**Scope:** Empirical evaluation of **Engine 11 — ASTRAEA Financial Foundation Model (AFFM)** addressing **RQ2** (multimodal self-supervised transfer, low-label sample efficiency, multi-task negative transfer under PCGrad, and full-graph SSL under distribution shift) on real-world **Taiwan Credit (`30,000` borrowers)** and **Elliptic Bitcoin (`203,769` nodes)**.

- **Command:** `python -m research.experiments.real_world_phase7_affm`
- **Logged BenchmarkEntry:** `run_4c5b3c8f7b2d` (`is_synthetic=False`, promoted to `VALIDATED` as `mdl_8a24a5e4a6ec`).

---

## 1. Experiment 7A — Multimodal SSL Pretraining & Low-Label Transfer (Taiwan Credit 30k)

- **Modalities Fused:** Structured tabular attributes (`10` features) + 5-month causal behavioral sequences `(N, 5, 3)` (`TemporalSequenceEncoder`) + structured account narrative vectors `(N, 32)` (`FinancialDocumentEncoder`) via modality-masked `CrossModalAlignmentFusion` + variational probabilistic bottleneck (`d_model = 64`).
- **Stage 1 SSL Convergence:** Pretraining loss dropped `1.8327 -> 1.2109` (`masked MSE = 0.1855`) using strictly unlabeled training borrowers (`n = 22,500`, zero holdout exposure).

| Labeled Fraction (`n`) | Scratch Multimodal AUC | SSL-Pretrained AFFM AUC | Delta AUC | Paired Bootstrap p-value |
| :--- | :---: | :---: | :---: | :---: |
| **5% (`n = 1,125`)** | 0.6861 | **0.6998** | **`+0.0138`** | **`0.0050` (Significant)** |
| **15% (`n = 3,375`)** | 0.7548 | 0.7480 | `-0.0067` | `0.1095` (n.s.) |
| **100% (`n = 22,500`)** | 0.7770 | 0.7729 | `-0.0042` | `0.1343` (n.s.) |

**Empirical Finding:** Self-supervised multimodal pretraining delivers a **statistically significant `+1.38` AUC gain (`p = 0.0050`) in the scarce-label (`5%`) regime**, whereas abundant supervised labels (`15%–100%`) close the gap—directly validating ASTRAEA's progressive scaling hypothesis.

---

## 2. Experiment 7B — Multi-Task Joint Learning & Negative Transfer Audit (PCGrad)

Jointly fine-tuned `AFFM` on **Credit Default (`credit_default`, binary ROC-AUC)** + **Month-6 Utilization Forecast (`risk_forecast`, regression MAE)** with PCGrad gradient-conflict projection:

| Task | Single-Task SSL AFFM | Joint PCGrad AFFM | Signed Transfer Delta | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: |
| Credit Default (`ROC-AUC`, higher better) | 0.7729 | **0.7732** | `+0.0003` | Neutral / Protected |
| Utilization Forecast (`MAE`, lower better) | **0.0555** | 0.0688 | **`-0.0133`** | **Negative Transfer Flagged** |

**Empirical Finding:** PCGrad protected the primary binary credit risk head from degradation (`+0.0003`), while the automated Negative Transfer Audit transparently detected `-0.0133 MAE` degradation on the auxiliary continuous regression task due to differing loss scales—demonstrating why ASTRAEA enforces per-task negative-transfer auditing rather than masking regressions behind aggregate scores.

---

## 3. Experiment 7C — Full-Graph Masked SSL AFFM on Elliptic Bitcoin (203,769 Nodes)

Pretrained masked reconstruction across all `t <= 34` Bitcoin nodes (including unlabeled background nodes) + fine-tuned on `t <= 30`, evaluated strictly OOT on `t = 35–49`:
- **OOT ROC-AUC:** **`0.8841`** (highest standalone graph neural model across Phases 3 & 7, beating GraphSAGE `0.8700`, GATv2 `0.8547`, and TGN `0.8704`).
- **OOT PR-AUC:** `0.3801` (`Pre-Shift t=35–42`: `0.4483`, **`Post-Shift t=43–49`: `0.0473`** — `+67%` relative over Tabular XGBoost's `0.0283`).
- **Probabilistic Shift Sensitivity:** Mean latent bottleneck uncertainty rose automatically across the dark-market shutdown (`0.7784` pre-shift -> `0.7846` post-shift).
