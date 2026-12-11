"""
seam_core/topology.py
Algebraic topology & Betti proxy engine (H0, H1, H2) with exact H2 void localization.
"""
from dataclasses import dataclass
import math
from typing import Sequence, Tuple
from .core import SimplexState, EQUILIBRIUM_TARGET, TRIAD_BUDGET

DEFAULT_VOID_THRESHOLD = 0.55


@dataclass
class TopologySignature:
    """Geometric signature capturing Betti proxies across simplex trajectories."""
    h0_dispersion: float      # Mean pairwise distance (vertex spread)
    h1_loop_area: float       # Cyclic triangular area spanned on the 2-simplex
    h2_void_tension: float    # Hollow interior cavity tension (0.0 to 1.0)
    persistence_ratio: float  # Ratio of structural loop stability to dispersion


@dataclass
class TopologicalVoid:
    """Exact coordinate localization of a missing node in the 3+1 simplex."""
    void_score: float
    target_E: float
    target_B: float
    target_C: float
    missing_loop_h1: bool
    dominant_deficit: str  # "E" (Novelty), "B" (Grounding), or "C" (Structure)


def _dist_3d(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
    )


def _triangle_area(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    c: Tuple[float, float, float],
) -> float:
    """Computes 3D triangle area via cross-product magnitude."""
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    return 0.5 * math.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)


class TopologyBridge:
    """Extracts topological invariants and detects unoccupied H2 simplex voids."""

    @staticmethod
    def _extract_pre_damped_points(
        states: Sequence[SimplexState],
    ) -> list[Tuple[float, float, float]]:
        """Uses pre-damped coordinates so stabilization never hides true voids."""
        return [(s.pre_E, s.pre_B, s.pre_C) for s in states]

    def compute_signature(self, states: Sequence[SimplexState]) -> TopologySignature:
        """Computes H0 dispersion, H1 cyclic area, and H2 void tension."""
        pts = self._extract_pre_damped_points(states)
        n = len(pts)

        if n == 0:
            return TopologySignature(0.0, 0.0, 1.0, 0.0)
        if n == 1:
            return TopologySignature(0.0, 0.0, 0.85, 0.0)

        # 1. H0 Dispersion: Mean pairwise Euclidean distance
        pair_dists = [
            _dist_3d(pts[i], pts[j])
            for i in range(n)
            for j in range(i + 1, n)
        ]
        h0_dispersion = sum(pair_dists) / len(pair_dists)

        # 2. H1 Cyclic Loop Area: Maximum simplex triangle area across consecutive triads
        h1_loop_area = 0.0
        if n >= 3:
            areas = [
                _triangle_area(pts[i], pts[(i + 1) % n], pts[(i + 2) % n])
                for i in range(n)
            ]
            h1_loop_area = max(areas)

        # 3. H2 Void Tension: Measures hollow distance from the centroid/equilibrium
        centroid = (
            sum(p[0] for p in pts) / n,
            sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n,
        )
        min_dist_to_center = min(
            _dist_3d(p, (EQUILIBRIUM_TARGET, EQUILIBRIUM_TARGET, EQUILIBRIUM_TARGET))
            for p in pts
        )
        centroid_offset = _dist_3d(
            centroid, (EQUILIBRIUM_TARGET, EQUILIBRIUM_TARGET, EQUILIBRIUM_TARGET)
        )

        # Normalized hollow tension (max simplex radius is ~0.8165)
        raw_void = (min_dist_to_center + centroid_offset) / 0.8165
        h2_void_tension = round(min(1.0, raw_void), 6)

        persistence_ratio = round(
            h1_loop_area / (h0_dispersion + 1e-6), 6
        )

        return TopologySignature(
            h0_dispersion=round(h0_dispersion, 6),
            h1_loop_area=round(h1_loop_area, 6),
            h2_void_tension=h2_void_tension,
            persistence_ratio=persistence_ratio,
        )

    def detect_topological_voids(
        self,
        states: Sequence[SimplexState],
        threshold: float = DEFAULT_VOID_THRESHOLD,
    ) -> TopologicalVoid | None:
        """
        Flags hollow simplex orbits (void_score >= 0.55) and computes exact
        (target_E, target_B, target_C) coordinates of the missing stabilizing node.
        """
        pts = self._extract_pre_damped_points(states)
        if not pts:
            return TopologicalVoid(
                void_score=1.0,
                target_E=EQUILIBRIUM_TARGET,
                target_B=EQUILIBRIUM_TARGET,
                target_C=EQUILIBRIUM_TARGET,
                missing_loop_h1=True,
                dominant_deficit="B",
            )

        sig = self.compute_signature(states)
        n = len(pts)

        # Compute current cluster centroid
        mean_e = sum(p[0] for p in pts) / n
        mean_b = sum(p[1] for p in pts) / n
        mean_c = sum(p[2] for p in pts) / n

        # Project antipodal coordinate across the 0.3333 equilibrium center
        # to find the exact unoccupied counterweight on the 0.9999 triad
        raw_target_e = max(0.0001, (2.0 * EQUILIBRIUM_TARGET) - mean_e)
        raw_target_b = max(0.0001, (2.0 * EQUILIBRIUM_TARGET) - mean_b)
        raw_target_c = max(0.0001, (2.0 * EQUILIBRIUM_TARGET) - mean_c)

        scale = TRIAD_BUDGET / (raw_target_e + raw_target_b + raw_target_c)
        target_e = round(raw_target_e * scale, 6)
        target_b = round(raw_target_b * scale, 6)
        target_c = round(TRIAD_BUDGET - (target_e + target_b), 6)

        # Calculate void_score combining H2 cavity tension and missing H1 closure
        missing_h1 = (n < 3) or (sig.h1_loop_area < 0.005)
        h1_penalty = 0.15 if missing_h1 else 0.0
        void_score = round(min(1.0, sig.h2_void_tension + h1_penalty), 6)

        if void_score < threshold:
            return None

        deficits = {"E": target_e, "B": target_b, "C": target_c}
        dominant_deficit = max(deficits, key=deficits.get)  # type: ignore[arg-type]

        return TopologicalVoid(
            void_score=void_score,
            target_E=target_e,
            target_B=target_b,
            target_C=target_c,
            missing_loop_h1=missing_h1,
            dominant_deficit=dominant_deficit,
        )
