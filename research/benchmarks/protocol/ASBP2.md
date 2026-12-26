# ASTRAEA Scientific Benchmark Protocol v2 (ASBP-2)

**Status:** Active Mandatory Standard for ASTRAEA Research Release v2  
**Scope:** All 12 Engines (10 Confirmatory Lanes + 2 System Assurance/Simulation Lanes + 6 Cross-Engine Hybrid Experiments + Arms A–H Ablations)

---

## 1. Core Invariants

1. **Clean-Tree Confirmatory Execution (`git_dirty: false`):** No run may be marked `confirmatory_eligible=True` unless `git_dirty == False`, `git_commit` and `git_tree_sha` are recorded, `requirements.lock` SHA-256 is captured, and the dataset SHA-256 digest is verified.
2. **No Collapsed Multi-Dataset Split Labels:** Every dataset/task retains its own immutable split artifact (`research/benchmarks/artifacts/splits/<split_id>.json`) with explicit temporal, entity, graph, or rolling-origin validation semantics.
3. **Zero Hardcoded Statistical Tests:** Every reported p-value and confidence interval must be computed directly from persisted paired prediction artifacts (`research/benchmarks/artifacts/predictions/`) and saved to `research/benchmarks/artifacts/statistical_tests/`.
4. **Dependence-Aware Resampling:**
   - Independent observations: Paired percentile bootstrap (`>= 2,000` replicates for final confirmatory comparisons).
   - Temporal transaction streams & quarterly series: Moving-block bootstrap + Diebold–Mariano forecast tests.
   - Repeated borrowers / accounts: Entity cluster bootstrap.
   - Temporal financial graphs (Elliptic): Timestep-block + neighborhood cluster bootstrap.
5. **Three-Level Evidence Hierarchy:**
   - **Level 1 (`COMPETITIVE`):** Statistically non-inferior to the strongest baseline and passes all operational/calibration/governance gates.
   - **Level 2 (`SUPERIOR`):** Practically meaningful positive improvement over the strongest credible baseline, Holm-Bonferroni adjusted significance / CI support, and survives pre-registered robustness checks.
   - **Level 3 (`GENERALIZABLE_SUPERIORITY`):** Level 2 improvement replicated across independent datasets or genuinely independent evaluation windows, plus measurable incremental cross-engine hybrid gain.
6. **Three Orthogonal Scorecards (Never Collapsed):**
   - `Scientific Superiority`: Empirical edge against credible literature baselines.
   - `Operational Quality`: Calibration, latency, memory, budget/constraint adherence, security.
   - `Research Maturity`: Clean-tree reproducibility, artifact completeness, statistical power, negative-result transparency.
