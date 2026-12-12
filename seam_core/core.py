"""
seam_core/core.py
Conserved 3+1 Barycentric Simplex Kernel (E + B + C + O = 1.0000)
"""
from dataclasses import dataclass
import math
from typing import Tuple

EQUILIBRIUM_TARGET = 0.3333
OBSERVER_SEAM = 0.0001
TRIAD_BUDGET = 0.9999  # 1.0000 - 0.0001
DAMPING_FACTOR = 0.65
ESCALATION_ATTENUATION = 0.90
CRITICALITY_LIMIT = 0.40
BALANCE_FLOOR = 0.20


@dataclass
class SimplexState:
    """Represents a conserved 3+1 state at a specific recursion depth."""
    E: float = EQUILIBRIUM_TARGET  # Entropy / Change / Novelty
    B: float = EQUILIBRIUM_TARGET  # Balance / Grounding / Binding
    C: float = EQUILIBRIUM_TARGET  # Criticality / Efficiency / Focus
    O: float = OBSERVER_SEAM       # Irreducible Seam / Observer Thread
    depth: int = 0

    # Pre-damped trajectories preserved for H1/H2 topological void detection
    pre_E: float = EQUILIBRIUM_TARGET
    pre_B: float = EQUILIBRIUM_TARGET
    pre_C: float = EQUILIBRIUM_TARGET
    in_shock: bool = False

    def __post_init__(self) -> None:
        self.normalize()
        if (
            self.pre_E == EQUILIBRIUM_TARGET
            and self.pre_B == EQUILIBRIUM_TARGET
            and self.pre_C == EQUILIBRIUM_TARGET
        ):
            self.pre_E = self.E
            self.pre_B = self.B
            self.pre_C = self.C
            

    def normalize(self) -> None:
        """Projects (E, B, C) onto the 0.9999 triad while locking O = 0.0001."""
        total_triad = self.E + self.B + self.C
        if total_triad <= 0.0:
            self.E = EQUILIBRIUM_TARGET
            self.B = EQUILIBRIUM_TARGET
            self.C = EQUILIBRIUM_TARGET
        else:
            scale = TRIAD_BUDGET / total_triad
            self.E = round(self.E * scale, 6)
            self.B = round(self.B * scale, 6)
            # Absorb floating-point rounding into C to guarantee exact 1.0000 unity
            self.C = round(TRIAD_BUDGET - (self.E + self.B), 6)
        self.O = OBSERVER_SEAM

    @property
    def total_conservation(self) -> float:
        """Verifies strict E + B + C + O = 1.0000 unity."""
        return round(self.E + self.B + self.C + self.O, 6)

    @property
    def seam_shear(self) -> float:
        """Euclidean displacement from 0.3333 triadic homeostasis."""
        return math.sqrt(
            (self.E - EQUILIBRIUM_TARGET) ** 2
            + (self.B - EQUILIBRIUM_TARGET) ** 2
            + (self.C - EQUILIBRIUM_TARGET) ** 2
        )


class ConservedSeamCore:
    """Flight-controller kernel governing transitions, stabilization, and shock routing."""

    def step(self, state: SimplexState, delta_e: float, delta_b: float, delta_c: float) -> SimplexState:
        """Applies a perturbation, preserves pre-damped coords, and enforces stability."""
        raw_e = max(0.0001, state.E + delta_e)
        raw_b = max(0.0001, state.B + delta_b)
        raw_c = max(0.0001, state.C + delta_c)

        # Normalize raw trajectory first to capture true pre-damped geometry
        raw_sum = raw_e + raw_b + raw_c
        pre_e = (raw_e / raw_sum) * TRIAD_BUDGET
        pre_b = (raw_b / raw_sum) * TRIAD_BUDGET
        pre_c = TRIAD_BUDGET - (pre_e + pre_b)

        shock_triggered = (pre_c > CRITICALITY_LIMIT) or (pre_b < BALANCE_FLOOR)

        if shock_triggered:
            # MODE_A_HARD_STABILIZE: Apply 0.65 damping toward 0.3333 equilibrium
            next_e = EQUILIBRIUM_TARGET + DAMPING_FACTOR * (pre_e - EQUILIBRIUM_TARGET)
            next_b = EQUILIBRIUM_TARGET + DAMPING_FACTOR * (pre_b - EQUILIBRIUM_TARGET)
            next_c = EQUILIBRIUM_TARGET + DAMPING_FACTOR * (pre_c - EQUILIBRIUM_TARGET)
        else:
            next_e, next_b, next_c = pre_e, pre_b, pre_c

        return SimplexState(
            E=next_e,
            B=next_b,
            C=next_c,
            O=OBSERVER_SEAM,
            depth=state.depth,
            pre_E=round(pre_e, 6),
            pre_B=round(pre_b, 6),
            pre_C=round(pre_c, 6),
            in_shock=shock_triggered,
        )

    def unified_cut(self, child_state: SimplexState) -> Tuple[float, float, float]:
        """Routes a 0.9x dampened shock vector upward from depth d to parent depth d-1."""
        shock_e = ESCALATION_ATTENUATION * (child_state.pre_E - EQUILIBRIUM_TARGET)
        shock_b = ESCALATION_ATTENUATION * (child_state.pre_B - EQUILIBRIUM_TARGET)
        shock_c = ESCALATION_ATTENUATION * (child_state.pre_C - EQUILIBRIUM_TARGET)
        return (round(shock_e, 6), round(shock_b, 6), round(shock_c, 6))
