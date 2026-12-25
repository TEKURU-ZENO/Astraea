"""Negative Transfer Matrix & Representation Transfer Evaluation Utilities (Engine 11)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NegativeTransferAudit(BaseModel):
    """Explicitly quantifies whether joint multi-task training helps or hurts each task vs single-task."""

    task_single_scores: dict[str, float]
    task_joint_scores: dict[str, float]
    transfer_deltas: dict[str, float]  # joint - single (positive = positive transfer for higher-is-better)
    higher_is_better: dict[str, bool]
    negative_transfer_detected: bool
    summary_notes: list[str] = Field(default_factory=list)


def audit_negative_transfer(
    single_scores: dict[str, float],
    joint_scores: dict[str, float],
    higher_is_better: dict[str, bool],
    tolerance: float = 0.005,
) -> NegativeTransferAudit:
    """Compare single-task vs multi-task metrics and flag any negative transfer exceeding tolerance."""
    deltas: dict[str, float] = {}
    notes: list[str] = []
    neg_found = False

    for task, s_val in single_scores.items():
        if task not in joint_scores:
            continue
        j_val = joint_scores[task]
        hib = higher_is_better.get(task, True)
        # Positive delta always means improvement
        delta = (j_val - s_val) if hib else (s_val - j_val)
        deltas[task] = round(float(delta), 5)
        if delta < -tolerance:
            neg_found = True
            notes.append(
                f"Negative transfer on '{task}': joint={j_val:.4f} vs single={s_val:.4f} (signed delta={delta:+.4f})"
            )
        elif delta > tolerance:
            notes.append(
                f"Positive transfer on '{task}': joint={j_val:.4f} vs single={s_val:.4f} (signed delta={delta:+.4f})"
            )
        else:
            notes.append(
                f"Neutral transfer on '{task}': joint={j_val:.4f} vs single={s_val:.4f} (within ±{tolerance})"
            )

    return NegativeTransferAudit(
        task_single_scores=single_scores,
        task_joint_scores=joint_scores,
        transfer_deltas=deltas,
        higher_is_better=higher_is_better,
        negative_transfer_detected=neg_found,
        summary_notes=notes,
    )
