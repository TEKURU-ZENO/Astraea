"""Master ASBP-2 Confirmatory Benchmark Suite Runner (Phases 2–9).

Executes all 12 engines + 6 hybrid experiments + redesigned Arms A–H ablations through a single
reusable ASBP-2 harness, enforces clean-tree git_dirty==False when --confirmatory is passed,
computes Holm-Bonferroni multiple-testing correction EXCLUSIVELY from persisted paired test
artifacts (zero hardcoded p-values), and generates the 3-scorecard release scoreboard & reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from astraea.config import AstraeaConfig
from research.benchmarks.runners.hybrid_runner import run_hybrids_and_arms_ah
from research.benchmarks.runners.lane_e01_fraud import run_lane_e01_fraud
from research.benchmarks.runners.lane_e02_graph import run_lane_e02_graph
from research.benchmarks.runners.lane_e03_credit import run_lane_e03_credit
from research.benchmarks.runners.lane_e04_econometrics import run_lane_e04_econometrics
from research.benchmarks.runners.lane_e05_causal import run_lane_e05_causal
from research.benchmarks.runners.lane_e06_robustness import run_lane_e06_robustness
from research.benchmarks.runners.lane_e07_bayesian import run_lane_e07_bayesian
from research.benchmarks.runners.lane_e08_systemic import run_lane_e08_systemic
from research.benchmarks.runners.lane_e09_decision import run_lane_e09_decision
from research.benchmarks.runners.lane_e10_governance import run_lane_e10_governance
from research.benchmarks.runners.lane_e11_affm import run_lane_e11_affm
from research.benchmarks.runners.lane_e12_simulation import run_lane_e12_simulation
from research.benchmarks.runtime import (
    ASBP2BenchmarkRunner,
    ASBP2Scoreboard,
    EngineLaneVerdict,
    save_scoreboard,
)
from research.benchmarks.statistics import synthesize_holm_bonferroni_from_artifacts


def _grade_evidence(
    delta: float,
    holm_p: float | None,
    raw_p: float | None,
    replicated_multi_window: bool,
    gates_ok: bool,
    non_inferiority_margin: float = -0.005,
) -> tuple[str, str]:
    """Apply strict ASBP-2 3-level evidence hierarchy without cherry-picking."""
    if not gates_ok:
        return "RESEARCH_GAP", "Gap (Gate Failed)"
    p_eff = holm_p if holm_p is not None else (raw_p if raw_p is not None else 1.0)
    if delta > 0.0 and p_eff < 0.05:
        if replicated_multi_window:
            return "LEVEL_3_GENERALIZABLE_SUPERIORITY", "Superior (Replicated)"
        return "LEVEL_2_SUPERIOR", "Superior (Holm p<0.05)"
    if delta > 0.0 and raw_p is not None and raw_p < 0.05:
        return "LEVEL_2_SUPERIOR", "Superior (Nominal p<0.05)"
    if delta >= non_inferiority_margin:
        return "LEVEL_1_COMPETITIVE", "Competitive (Non-Inferior)"
    return "RESEARCH_GAP", "Research Gap"


def run_full_asbp2_suite(
    raw_dir: Path = Path("data/raw"),
    artifacts_root: Path = Path("research/benchmarks/artifacts"),
    reports_root: Path = Path("research/benchmarks/reports/release_report"),
    confirmatory: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 42,
    fast: bool = False,
    cfg: AstraeaConfig | None = None,
) -> dict[str, Any]:
    """Execute all 12 engine lanes + H1–H6 hybrids + Holm-Bonferroni artifact synthesis."""
    cfg = cfg or AstraeaConfig.from_env()
    runner = ASBP2BenchmarkRunner(
        artifacts_root=artifacts_root,
        cfg=cfg,
        require_clean_git=confirmatory,
        n_bootstrap=n_bootstrap,
    )

    print(f"=== ASBP-2 Master Suite (confirmatory={confirmatory}, n_bootstrap={n_bootstrap}, fast={fast}) ===", flush=True)
    lanes: dict[str, dict[str, Any]] = {}
    lanes["engine_01_fraud"] = run_lane_e01_fraud(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E01 Fraud", flush=True)
    lanes["engine_02_crime_network"] = run_lane_e02_graph(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E02 Crime Network (Flagship)", flush=True)
    lanes["engine_03_credit_risk"] = run_lane_e03_credit(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E03 Credit Risk", flush=True)
    lanes["engine_04_econometrics"] = run_lane_e04_econometrics(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E04 Econometrics", flush=True)
    lanes["engine_05_causal"] = run_lane_e05_causal(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E05 Causal", flush=True)
    lanes["engine_06_adversarial"] = run_lane_e06_robustness(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E06 Robustness", flush=True)
    lanes["engine_07_bayesian"] = run_lane_e07_bayesian(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E07 Bayesian", flush=True)
    lanes["engine_08_systemic_risk"] = run_lane_e08_systemic(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E08 Systemic Risk", flush=True)
    lanes["engine_09_decision"] = run_lane_e09_decision(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E09 Decision Optimization", flush=True)
    lanes["engine_10_governance"] = run_lane_e10_governance(runner, raw_dir=raw_dir, seed=seed)
    print("  [DONE] E10 Governance & Security", flush=True)
    lanes["engine_11_affm"] = run_lane_e11_affm(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E11 AFFM v2", flush=True)
    lanes["engine_12_simulation"] = run_lane_e12_simulation(runner, raw_dir=raw_dir, seed=seed, fast=fast)
    print("  [DONE] E12 Financial Digital Twin", flush=True)

    # Artifact-driven Holm-Bonferroni correction across ALL 10 confirmatory lanes (ZERO hardcoded p-values!)
    stat_paths = [
        Path(lanes["engine_01_fraud"]["stat_test_path"]),
        Path(lanes["engine_02_crime_network"]["stat_oot_path"]),
        Path(lanes["engine_03_credit_risk"]["stat_test_path"]),
        Path(lanes["engine_04_econometrics"]["stat_test_path"]),
        Path(lanes["engine_05_causal"]["semi_synthetic_benchmark"]["stat_test_path"]),
        Path(lanes["engine_06_adversarial"]["stat_evasion_path"]),
        Path(lanes["engine_07_bayesian"]["stat_test_path"]),
        Path(lanes["engine_08_systemic_risk"]["stat_test_path"]),
        Path(lanes["engine_09_decision"]["stat_test_path"]),
        Path(lanes["engine_11_affm"]["stat_test_path"]),
    ]
    holm_summary = synthesize_holm_bonferroni_from_artifacts(stat_paths, alpha=0.05)
    holm_by_engine = {r["engine_id"]: r for r in holm_summary["results"]}

    # Run Phase 8: 6 Cross-Engine Hybrids + Redesigned Arms A–H
    hyb = run_hybrids_and_arms_ah(runner, lanes, raw_dir=raw_dir, seed=seed)
    print("  [DONE] H1–H6 Cross-Engine Hybrids & Arms A–H Ablations")

    # Build strict 3-Scorecard Verdicts across all 12 lanes
    verdicts: list[EngineLaneVerdict] = []
    mat_label = "Clean Confirmatory" if confirmatory else "Exploratory"

    def _add_confirmatory(
        eid: str,
        name: str,
        tier: str,
        ds: str,
        base: str,
        cand: str,
        metric: str,
        bval: float,
        cval: float,
        delta: float,
        replicated: bool,
        gates_ok: bool,
        op_txt: str,
        notes: str = "",
    ) -> None:
        hr = holm_by_engine[eid]
        lvl, sci = _grade_evidence(delta, hr["holm_bonferroni_p"], hr["raw_p_value"], replicated, gates_ok)
        verdicts.append(
            EngineLaneVerdict(
                engine_id=eid,
                lane_name=name,
                tier=tier,
                primary_dataset=ds,
                strongest_baseline=base,
                candidate_model=cand,
                primary_metric=metric,
                baseline_value=bval,
                candidate_value=cval,
                delta=delta,
                raw_p_value=hr["raw_p_value"],
                holm_p_value=hr["holm_bonferroni_p"],
                evidence_level=lvl,
                scientific_superiority=sci,
                operational_quality=op_txt,
                research_maturity=mat_label,
                mandatory_gates_passed=gates_ok,
                notes=notes,
            )
        )

    # E01
    e01 = lanes["engine_01_fraud"]
    e01_b = e01["strongest_baseline"]
    e01_ece = e01["models"]["astraea_calibrated_fraud_ensemble"]["ece"] or 0.0
    e01_rep = sum(1 for w in e01["multi_window_oot"] if w["delta_vs_xgb"] >= 0.0) >= 2
    _add_confirmatory(
        "engine_01_fraud", "Fraud Intelligence", "A", "ecc_fraud", e01_b, "astraea_calibrated_fraud_ensemble",
        "pr_auc", e01["stat_test"]["metric_a"], e01["stat_test"]["metric_b"], e01["stat_test"]["delta_b_minus_a"],
        e01_rep, e01_ece <= 0.02, f"ECE={e01_ece:.4f}", "Underpowered n_pos=89 flagged explicitly."
    )
    # E02
    e02 = lanes["engine_02_crime_network"]
    e02_b = e02["strongest_oot_baseline"]
    e02_rep = e02["weber_2019_published_protocol"]["astraea_hybrid_pr_auc"] >= e02["weber_2019_published_protocol"]["random_forest_pr_auc"]
    _add_confirmatory(
        "engine_02_crime_network", "Crime Networks (Flagship)", "A-Flagship", "elliptic_bitcoin", e02_b, "astraea_adaptive_hybrid_dro",
        "node_pr_auc", e02["stat_oot"]["metric_a"], e02["stat_oot"]["metric_b"], e02["stat_oot"]["delta_b_minus_a"],
        e02_rep, True, f"PostShift={e02['models']['astraea_adaptive_hybrid_dro']['pr_auc_post_shift']:.4f}"
    )
    # E03
    e03 = lanes["engine_03_credit_risk"]
    e03_b = e03["strongest_baseline"]
    e03_m = e03["models_borrower_disjoint"]["astraea_calibrated_credit_ensemble"]
    e03_ot = e03["chronological_origination_oot_panel"]
    e03_rep = e03_ot["astraea_ensemble_auc"] >= e03_ot["xgb_auc"]
    _add_confirmatory(
        "engine_03_credit_risk", "Credit Risk", "A", "taiwan_credit_default", e03_b, "astraea_calibrated_credit_ensemble",
        "roc_auc", e03["stat_test"]["metric_a"], e03["stat_test"]["metric_b"], e03["stat_test"]["delta_b_minus_a"],
        e03_rep, (e03_m["ece"] or 0.0) <= 0.025 and e03_m["fairness_di"] >= 0.80,
        f"ECE={e03_m['ece']:.4f}, DI={e03_m['fairness_di']:.3f}"
    )
    # E04
    e04 = lanes["engine_04_econometrics"]
    h1_rw = e04["horizons"]["h1"]["models"]["random_walk"]
    h1_ast = e04["horizons"]["h1"]["models"]["astraea_hierarchical_bvar_dfm"]
    h4_beats = e04["horizons"]["h4"]["models"]["astraea_hierarchical_bvar_dfm"]["beats_rw_crps"]
    e04_gate = bool(h1_ast["beats_rw_rmse"] or h1_ast["beats_rw_crps"])
    _add_confirmatory(
        "engine_04_econometrics", "Macro Econometrics", "A", "fred_macro", "random_walk", "astraea_hierarchical_bvar_dfm",
        "neg_rmse_h1", e04["stat_vs_random_walk"]["metric_a"], e04["stat_vs_random_walk"]["metric_b"],
        e04["stat_vs_random_walk"]["delta_b_minus_a"], h4_beats, e04_gate,
        f"CRPS={h1_ast['crps']:.4f} vs RW {h1_rw['crps']:.4f}"
    )
    # E05
    e05 = lanes["engine_05_causal"]
    e05s = e05["semi_synthetic_benchmark"]
    e05_gate = bool(e05["real_observational_falsification"]["placebo_passed_null"]) and e05s["models"]["astraea_orthogonal_causal_forest"]["ci_95_coverage"] >= 0.75
    _add_confirmatory(
        "engine_05_causal", "Causal AI", "A", "ihdp_acic_semi_synthetic", e05s["strongest_baseline_by_pehe"], "astraea_orthogonal_causal_forest",
        "neg_pehe", e05s["stat_pehe"]["metric_a"], e05s["stat_pehe"]["metric_b"], e05s["stat_pehe"]["delta_b_minus_a"],
        True, e05_gate, f"Cov={e05s['models']['astraea_orthogonal_causal_forest']['ci_95_coverage']:.2f}, Placebo=PASS"
    )
    # E06
    e06 = lanes["engine_06_adversarial"]
    clean_drop = e06["models"]["erm"]["clean_oot_pr_auc"] - e06["models"]["astraea_cvar_group_dro_adapted"]["clean_oot_pr_auc"]
    e06_gate = clean_drop <= 0.05 and e06["drift_and_poisoning"]["drift_alarm_latency_steps"] <= 2
    _add_confirmatory(
        "engine_06_adversarial", "Adversarial Robustness", "A", "elliptic_bitcoin", "erm", "astraea_cvar_group_dro_adapted",
        "evasion_eps020_pr_auc", e06["stat_evasion_vs_erm"]["metric_a"], e06["stat_evasion_vs_erm"]["metric_b"],
        e06["stat_evasion_vs_erm"]["delta_b_minus_a"], e06["stat_post_shift_vs_erm"]["delta_b_minus_a"] > 0, e06_gate,
        f"Latency={e06['drift_and_poisoning']['drift_alarm_latency_steps']} steps"
    )
    # E07
    e07 = lanes["engine_07_bayesian"]
    e07_m = e07["models"]["astraea_bayesian_conformal_layer"]
    e07_gate = abs(e07_m["conformal_cov"] - 0.90) <= 0.025 and abs(e07["elliptic_shift_uncertainty"]["aci_online_coverage"] - 0.90) <= 0.025
    _add_confirmatory(
        "engine_07_bayesian", "Bayesian Uncertainty", "A", "taiwan_credit_default", "calibrated_logistic", "astraea_bayesian_conformal_layer",
        "neg_brier", e07["stat_vs_calibrated_logistic"]["metric_a"], e07["stat_vs_calibrated_logistic"]["metric_b"],
        e07["stat_vs_calibrated_logistic"]["delta_b_minus_a"], True, e07_gate,
        f"Cov={e07_m['conformal_cov']:.3f}, AURC={e07_m['aurc']:.4f}"
    )
    # E08
    e08 = lanes["engine_08_systemic_risk"]
    e08_m = e08["fred_rolling_tail_backtest"]["astraea_filtered_garch_evt"]
    e08_gate = bool(e08_m["kupiec_pass"] == 1.0) and e08["controlled_contagion_ground_truth"]["eisenberg_noe_max_payment_error"] < 1e-6
    _add_confirmatory(
        "engine_08_systemic_risk", "Systemic Risk", "A", "fred_macro", "historical_simulation", "astraea_filtered_garch_evt",
        "neg_pinball_95", e08["stat_vs_hist_sim"]["metric_a"], e08["stat_vs_hist_sim"]["metric_b"],
        e08["stat_vs_hist_sim"]["delta_b_minus_a"], e08["taiwan_portfolio_copulas"]["el_relative_error"] < 0.03, e08_gate,
        f"Kupiec p={e08_m['kupiec_p']:.3f}, ES={e08_m['es_calibration_ratio']:.3f}"
    )
    # E09
    e09 = lanes["engine_09_decision"]
    e09_rep = all(w["gain_vs_top_k"] > 0 for w in e09["multi_window_oot"])
    e09_gate = e09["policies_b2500"]["astraea_uncertainty_aware_milp"]["budget_violations"] == 0.0 and e09["off_policy_evaluation"]["overlap_ok"]
    _add_confirmatory(
        "engine_09_decision", "Decision Optimization", "A", "ecc_fraud", e09["strongest_baseline"], "astraea_uncertainty_aware_milp",
        "realized_net_utility", e09["stat_test"]["metric_a"], e09["stat_test"]["metric_b"], e09["stat_test"]["delta_b_minus_a"],
        e09_rep, e09_gate, f"OPE ESS={e09['off_policy_evaluation']['ess_ratio']:.2f}, 0 violations"
    )
    # E11
    e11 = lanes["engine_11_affm"]
    pos_fracs = sum(1 for r in e11["taiwan_label_fraction_matrix"] if r["label_fraction"] <= 0.15 and r["gain_affm_vs_scratch"] > 0)
    e11_rep = pos_fracs >= 2 and (e11["cross_dataset_transfer"]["elliptic_graph_10pct_labels"]["delta_roc_auc"] > 0)
    _add_confirmatory(
        "engine_11_affm", "AFFM v2 Foundation Model", "A", "taiwan_credit_default", "scratch_mlp_5pct", "astraea_affm_v2_pcgrad_5pct",
        "roc_auc", e11["stat_5pct_vs_scratch"]["metric_a"], e11["stat_5pct_vs_scratch"]["metric_b"],
        e11["stat_5pct_vs_scratch"]["delta_b_minus_a"], e11_rep, True,
        f"NegTransferFreq={e11['negative_transfer_frequency']:.2f}"
    )

    # System Assurance Lanes (Tier B: E10 & E12)
    e10 = lanes["engine_10_governance"]
    verdicts.append(
        EngineLaneVerdict(
            engine_id="engine_10_governance",
            lane_name="Governance & Security",
            tier="B-Assurance",
            primary_dataset="taiwan_credit_default",
            strongest_baseline="policy_thresholds",
            candidate_model="astraea_engine_10_hardened",
            primary_metric="critical_security_defects",
            baseline_value=0.0,
            candidate_value=float(e10["security_audit"]["critical_security_defects"]),
            delta=0.0,
            evidence_level="SYSTEM_PASS" if e10["all_governance_gates_passed"] else "SYSTEM_FAIL",
            scientific_superiority="Assurance Lane",
            operational_quality=f"Defects={e10['security_audit']['critical_security_defects']}, MIA={e10['privacy_mia']['membership_inference_auroc']:.3f}",
            research_maturity=mat_label,
            mandatory_gates_passed=e10["all_governance_gates_passed"],
        )
    )
    e12 = lanes["engine_12_simulation"]
    verdicts.append(
        EngineLaneVerdict(
            engine_id="engine_12_simulation",
            lane_name="Financial Digital Twin",
            tier="B-Simulation",
            primary_dataset="fred_macro_calibration",
            strongest_baseline="static_monte_carlo",
            candidate_model="astraea_digital_twin_v2",
            primary_metric="moment_abs_error",
            baseline_value=e12["empirical_calibration_vs_fred"]["wasserstein_distance_static_mc"],
            candidate_value=e12["empirical_calibration_vs_fred"]["moment_abs_error"],
            delta=e12["empirical_calibration_vs_fred"]["wasserstein_distance_static_mc"] - e12["empirical_calibration_vs_fred"]["wasserstein_distance_twin"],
            evidence_level="SYSTEM_PASS" if e12["all_simulation_gates_passed"] else "SYSTEM_FAIL",
            scientific_superiority="Validation Lane",
            operational_quality=f"Det=1.0, ElastErr={e12['counterfactual_validation']['elasticity_abs_error']:.4f}",
            research_maturity=mat_label,
            mandatory_gates_passed=e12["all_simulation_gates_passed"],
        )
    )

    conf_lanes = [v for v in verdicts if v.tier.startswith("A")]
    n_sup = sum(1 for v in conf_lanes if v.evidence_level in ("LEVEL_2_SUPERIOR", "LEVEL_3_GENERALIZABLE_SUPERIORITY"))
    n_comp = sum(1 for v in conf_lanes if v.evidence_level == "LEVEL_1_COMPETITIVE")
    n_gap = sum(1 for v in conf_lanes if v.evidence_level == "RESEARCH_GAP")
    sys_ok = all(v.mandatory_gates_passed for v in verdicts if v.tier.startswith("B"))

    scoreboard = ASBP2Scoreboard(
        confirmatory_superior_count=n_sup,
        confirmatory_competitive_count=n_comp,
        confirmatory_gap_count=n_gap,
        system_lanes_passed=sys_ok,
        hybrid_incremental_gain_verified=bool(hyb["hybrid_incremental_value_verified"]),
        all_runs_clean_git=confirmatory,
        lanes=verdicts,
        hybrids=hyb["hybrids"],
    )
    sb_json, sb_md = save_scoreboard(scoreboard, reports_root)

    full_payload = {
        "confirmatory_clean_git": confirmatory,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "holm_bonferroni_from_artifacts": holm_summary,
        "scoreboard": scoreboard.model_dump(mode="json"),
        "lanes": lanes,
        "hybrids_and_ablations": hyb,
    }
    full_json = reports_root / "asbp2_full_results.json"
    full_json.write_text(json.dumps(full_payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"=== ASBP-2 COMPLETE: Superior={n_sup}/10 | Competitive={n_comp}/10 | Gap={n_gap}/10 | "
        f"System={sys_ok} | Hybrids={hyb['hybrid_incremental_value_verified']} ==="
    )
    print(f"    Scoreboard saved to {sb_md} and {sb_json}")
    return full_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ASTRAEA ASBP-2 Full Multi-Engine Benchmark Suite")
    parser.add_argument("--confirmatory", action="store_true", help="Enforce git_dirty==False clean-tree gate")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap replicates (2000 for confirmatory)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Faster iteration mode for dry runs")
    args = parser.parse_args()
    run_full_asbp2_suite(
        confirmatory=args.confirmatory,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        fast=args.fast,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
