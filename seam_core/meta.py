"""
seam_core/meta.py
Tier 2 MetaPatternEngine: Renormalization endofunctor lifting SimplexState clusters
into scale_depth=2+ Meta-Simplices while preserving local shock anomalies.
"""
from dataclasses import dataclass, field
import math
from typing import Sequence
from .core import (
    SimplexState,
    EQUILIBRIUM_TARGET,
    OBSERVER_SEAM,
    TRIAD_BUDGET,
)


@dataclass
class MetaSimplex:
    """Higher-order renormalized simplex summarizing a cluster of child states."""
    meta_id: str
    scale_depth: int
    state: SimplexState
    meta_lambda: float          # Inter-node variance / divergence across the cluster
    child_count: int
    preserved_shocks: list[SimplexState] = field(default_factory=list)


class MetaPatternEngine:
    """
    Lifts clusters of SimplexStates into higher-scale MetaSimplex objects
    without washing out high-shear topological anomalies.
    """

    def renormalize(
        self,
        meta_id: str,
        states: Sequence[SimplexState],
        target_depth: int = 2,
    ) -> MetaSimplex:
        if not states:
            base = SimplexState(depth=target_depth)
            return MetaSimplex(
                meta_id=meta_id,
                scale_depth=target_depth,
                state=base,
                meta_lambda=0.0,
                child_count=0,
            )

        n = len(states)
        # Separate normal flow nodes from shock anomalies so anomalies aren't averaged out
        shock_nodes = [s for s in states if s.in_shock or s.seam_shear > 0.18]
        normal_nodes = [s for s in states if s not in shock_nodes] or list(states)

        # Compute macro-centroid over baseline states
        mean_e = sum(s.E for s in normal_nodes) / len(normal_nodes)
        mean_b = sum(s.B for s in normal_nodes) / len(normal_nodes)
        mean_c = sum(s.C for s in normal_nodes) / len(normal_nodes)

        # Compute pre-damped macro-centroid so H2 void geometry survives across scales
        pre_e = sum(s.pre_E for s in states) / n
        pre_b = sum(s.pre_B for s in states) / n
        pre_c = sum(s.pre_C for s in states) / n

        # Compute Meta-Lambda (structural divergence across all child states)
        sq_devs = [
            (s.pre_E - pre_e) ** 2 + (s.pre_B - pre_b) ** 2 + (s.pre_C - pre_c) ** 2
            for s in states
        ]
        meta_lambda = round(math.sqrt(sum(sq_devs) / n), 6)

        # Normalize macro-state strictly to 1.0000
        triad_sum = mean_e + mean_b + mean_c
        scale = TRIAD_BUDGET / triad_sum
        norm_e = round(mean_e * scale, 6)
        norm_b = round(mean_b * scale, 6)
        norm_c = round(TRIAD_BUDGET - (norm_e + norm_b), 6)

        meta_state = SimplexState(
            E=norm_e,
            B=norm_b,
            C=norm_c,
            O=OBSERVER_SEAM,
            depth=target_depth,
            pre_E=round(pre_e, 6),
            pre_B=round(pre_b, 6),
            pre_C=round(pre_c, 6),
            in_shock=len(shock_nodes) > 0,
        )

        return MetaSimplex(
            meta_id=meta_id,
            scale_depth=target_depth,
            state=meta_state,
            meta_lambda=meta_lambda,
            child_count=n,
            preserved_shocks=shock_nodes,
        )
