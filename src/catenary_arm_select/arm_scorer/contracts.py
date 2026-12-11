"""Data contracts for cantilever arm ranking gradient updates and Top-K selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catenary_arm_select.fitting_fold.contracts import ReducedGradient


@dataclass(frozen=True)
class ScorerConfig:
    """Hyperparameters governing ranking gradient regularization, clipping, and step decay."""

    regularization_l2: float = 0.01
    clip_norm: float = 1.5
    step_rate: float = 0.12
    decay_factor: float = 0.08
    downweight_score_penalty: float = 0.90
    tie_precision_digits: int = 12


@dataclass(frozen=True)
class ScorerState:
    """Immutable snapshot of ranking model weights, bias, and optimization step index."""

    weights: tuple[float, ...]
    bias: float
    step_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "step_index": self.step_index,
        }


@dataclass(frozen=True)
class RankedFitting:
    """Single ranked cantilever hardware model recommendation for a span query."""

    rank: int
    span_query_id: str
    fitting_sku: str
    section_id: str
    predicted_score: float
    guard_action: str
    guard_penalty: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "span_query_id": self.span_query_id,
            "fitting_sku": self.fitting_sku,
            "section_id": self.section_id,
            "predicted_score": self.predicted_score,
            "guard_action": self.guard_action,
            "guard_penalty": self.guard_penalty,
        }


@dataclass(frozen=True)
class StepUpdateResult:
    """Full diagnostics and deltas produced by one batch-invariant optimizer step."""

    previous_state: ScorerState
    updated_state: ScorerState
    reduced_gradient: ReducedGradient
    clipped_grad_weights: tuple[float, ...]
    clipped_grad_bias: float
    raw_grad_norm: float
    effective_grad_norm: float
    was_clipped: bool
    effective_lr: float
    delta_weights: tuple[float, ...]
    delta_bias: float
