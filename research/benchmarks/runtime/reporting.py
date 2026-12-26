"""ASBP-2 Three-Scorecard & Ten-Lane Evidence Scoreboard Generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EngineLaneVerdict(BaseModel):
    """Structured ASBP-2 verdict separating Scientific Superiority, Operational Quality, and Research Maturity."""

    engine_id: str
    lane_name: str
    tier: str
    primary_dataset: str
    strongest_baseline: str
    candidate_model: str
    primary_metric: str
    baseline_value: float
    candidate_value: float
    delta: float
    ci_95: tuple[float, float] | None = None
    raw_p_value: float | None = None
    holm_p_value: float | None = None
    evidence_level: str  # LEVEL_3_GENERALIZABLE_SUPERIORITY | LEVEL_2_SUPERIOR | LEVEL_1_COMPETITIVE | RESEARCH_GAP | SYSTEM_PASS | SYSTEM_FAIL
    scientific_superiority: str
    operational_quality: str
    research_maturity: str
    mandatory_gates_passed: bool
    notes: str = ""


class ASBP2Scoreboard(BaseModel):
    """Complete release scoreboard across 10 confirmatory lanes + 2 system lanes + 6 hybrids."""

    release_version: str = "ASTRAEA Research Release v2"
    confirmatory_superior_count: int
    confirmatory_competitive_count: int
    confirmatory_gap_count: int
    system_lanes_passed: bool
    hybrid_incremental_gain_verified: bool
    all_runs_clean_git: bool
    lanes: list[EngineLaneVerdict] = Field(default_factory=list)
    hybrids: list[dict[str, Any]] = Field(default_factory=list)


def render_scoreboard_markdown(board: ASBP2Scoreboard) -> str:
    """Render the three-scorecard ASBP-2 release scoreboard as clean GitHub-Flavored Markdown."""
    lines = [
        f"# {board.release_version} — ASBP-2 Ten-Lane & Hybrid Scoreboard",
        "",
        f"- **Confirmatory Lanes Superior (Level 2 / Level 3):** `{board.confirmatory_superior_count} / 10`",
        f"- **Confirmatory Lanes Competitive / Non-Inferior (Level 1):** `{board.confirmatory_competitive_count} / 10`",
        f"- **Documented Research Gaps:** `{board.confirmatory_gap_count} / 10`",
        f"- **System Assurance & Digital Twin Lanes (E10 & E12):** `{'PASS' if board.system_lanes_passed else 'FAIL'}`",
        f"- **Cross-Engine Hybrid Incremental Value Verified:** `{'PASS' if board.hybrid_incremental_gain_verified else 'FAIL'}`",
        f"- **All Confirmatory Runs Clean-Tree (`git_dirty: false`):** `{'YES' if board.all_runs_clean_git else 'NO'}`",
        "",
        "## 1. Engine-by-Engine Three-Scorecard Matrix",
        "",
        "| Engine | Tier | Strongest Baseline | Candidate | Metric | Baseline | Candidate | Delta | Holm $p$ | Evidence Level | Scientific | Operational | Maturity |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]
    for lane in board.lanes:
        hp = f"`{lane.holm_p_value:.4f}`" if lane.holm_p_value is not None else "N/A"
        lines.append(
            f"| `{lane.engine_id}` | {lane.tier} | `{lane.strongest_baseline}` | `{lane.candidate_model}` | "
            f"`{lane.primary_metric}` | `{lane.baseline_value:.4f}` | `{lane.candidate_value:.4f}` | "
            f"`{lane.delta:+.4f}` | {hp} | **{lane.evidence_level}** | {lane.scientific_superiority} | "
            f"{lane.operational_quality} | {lane.research_maturity} |"
        )
    if board.hybrids:
        lines.extend(
            [
                "",
                "## 2. Six Flagship Cross-Engine Hybrid Experiments (H1–H6)",
                "",
                "| Hybrid | Engines | Comparator | Primary Metric | Baseline | Hybrid | Incremental Gain | Status |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for h in board.hybrids:
            lines.append(
                f"| **{h['hybrid_id']}** | {h['engines']} | {h['comparator']} | `{h['metric']}` | "
                f"`{h['baseline_val']:.4f}` | `{h['hybrid_val']:.4f}` | `{h['gain']:+.4f}` | **{h['status']}** |"
            )
    return "\n".join(lines) + "\n"


def save_scoreboard(board: ASBP2Scoreboard, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "asbp2_scoreboard.json"
    md_path = output_dir / "asbp2_scoreboard.md"
    json_path.write_text(json.dumps(board.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_scoreboard_markdown(board), encoding="utf-8")
    return json_path, md_path
