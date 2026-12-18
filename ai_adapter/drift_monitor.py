"""
ai_adapter/drift_monitor.py
Inference-time trajectory monitor that detects reasoning loops, hallucination drift,
and in_shock boundaries during multi-step LLM generation.
"""
from dataclasses import dataclass
from typing import Sequence
from seam_core.core import ConservedSeamCore, SimplexState
from .simplex_encoder import AISimplexEncoder

@dataclass
class DriftReport:
    """Diagnostic status emitted after each reasoning step."""
    step_index: int
    state: SimplexState
    status: str              # "NOMINAL", "GROUNDED_LOCK", "LOOP_DETECTED", "DRIFT_SHOCK", or "CRITICAL_HALT"
    seam_shear: float
    correction_prompt: str

class DriftMonitor:
    """
    Monitors multi-step AI reasoning chains on the 3+1 simplex.
    Triggers MODE_A_HARD_STABILIZE and corrective steering when shock thresholds fire.
    """

    def __init__(
        self,
        encoder: AISimplexEncoder | None = None,
        max_consecutive_shocks: int = 3,
    ) -> None:
        self.encoder = encoder or AISimplexEncoder()
        self.core = ConservedSeamCore()
        self.max_consecutive_shocks = max_consecutive_shocks

        self.trajectory: list[SimplexState] = []
        self.consecutive_shocks: int = 0
        self._anchor_context: list[str] = []

    def set_grounding_anchors(self, anchors: Sequence[str]) -> None:
        """Locks verified facts/constraints that reasoning steps are measured against."""
        self._anchor_context = list(anchors)

    def observe_thought(self, thought_text: str) -> DriftReport:
        """Projects the latest reasoning step onto the simplex and checks stability."""
        prev_state = self.trajectory[-1] if self.trajectory else SimplexState()
        next_state = self.encoder.encode_step(
            thought_text,
            reference_context=self._anchor_context,
            current_state=prev_state,
        )
        self.trajectory.append(next_state)
        step_idx = len(self.trajectory)

        # Recognize verbatim factual grounding (high B) separately from unproductive looping
        is_grounded_lock = (
            not next_state.in_shock
            and next_state.B >= 0.45
            and next_state.C <= 0.40
        )

        is_looping = (
            not is_grounded_lock
            and step_idx >= 3
            and next_state.pre_E < 0.22
            and next_state.pre_C > 0.38
        )

        if next_state.in_shock or is_looping:
            self.consecutive_shocks += 1
        else:
            self.consecutive_shocks = 0

        if self.consecutive_shocks >= self.max_consecutive_shocks:
            return DriftReport(
                step_index=step_idx,
                state=next_state,
                status="CRITICAL_HALT",
                seam_shear=round(next_state.seam_shear, 4),
                correction_prompt=(
                    "HALT: Reasoning trajectory exceeded maximum consecutive shock limit. "
                    "Reset to verified grounding anchors before continuing."
                ),
            )

        if is_looping:
            return DriftReport(
                step_index=step_idx,
                state=next_state,
                status="LOOP_DETECTED",
                seam_shear=round(next_state.seam_shear, 4),
                correction_prompt=(
                    "STEER: Repetitive reasoning loop detected (low novelty E). "
                    "Introduce a distinct verification check or conclude with verified facts."
                ),
            )

        if next_state.in_shock:
            return DriftReport(
                step_index=step_idx,
                state=next_state,
                status="DRIFT_SHOCK",
                seam_shear=round(next_state.seam_shear, 4),
                correction_prompt=(
                    "STABILIZE: Trajectory drifted off grounding anchors (B < 0.20 or C > 0.40). "
                    "Re-align next step strictly with verified reference constraints."
                ),
            )

        status_label = "GROUNDED_LOCK" if is_grounded_lock else "NOMINAL"
        return DriftReport(
            step_index=step_idx,
            state=next_state,
            status=status_label,
            seam_shear=round(next_state.seam_shear, 4),
            correction_prompt="",
        )
