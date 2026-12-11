"""
tests/test_foundation.py
Verifies 3+1 simplex conservation, shock damping, H2 void localization, and RAG gating.
"""
import unittest
from seam_core.core import ConservedSeamCore, SimplexState, OBSERVER_SEAM
from seam_core.topology import TopologyBridge
from ai_adapter.simplex_encoder import AISimplexEncoder
from ai_adapter.void_rag_gate import VoidRAGGate


class TestTopologicalSeamFoundation(unittest.TestCase):

    def test_strict_simplex_conservation(self) -> None:
        core = ConservedSeamCore()
        state = SimplexState()
        self.assertEqual(state.total_conservation, 1.0000)
        self.assertEqual(state.O, OBSERVER_SEAM)

        # Apply extreme perturbations across 20 steps
        for i in range(20):
            state = core.step(state, delta_e=0.18, delta_b=-0.12, delta_c=0.09)
            self.assertEqual(state.total_conservation, 1.0000)
            self.assertEqual(state.O, 0.0001)

    def test_shock_stabilization_and_pre_damped_preservation(self) -> None:
        core = ConservedSeamCore()
        state = SimplexState()
        # Drive Balance below 0.20 floor to trigger MODE_A_HARD_STABILIZE
        shocked = core.step(state, delta_e=0.35, delta_b=-0.25, delta_c=0.10)
        self.assertTrue(shocked.in_shock)
        self.assertLess(shocked.pre_B, 0.20)
        self.assertGreater(shocked.B, shocked.pre_B)  # Damped back toward 0.3333
        self.assertEqual(shocked.total_conservation, 1.0000)

    def test_h2_void_detection_and_coordinates(self) -> None:
        bridge = TopologyBridge()
        # Cluster nodes heavily toward high E (novelty), leaving B (grounding) empty
        skewed_states = [
            SimplexState(E=0.70, B=0.15, C=0.1499),
            SimplexState(E=0.68, B=0.16, C=0.1599),
            SimplexState(E=0.72, B=0.14, C=0.1399),
        ]
        void = bridge.detect_topological_voids(skewed_states, threshold=0.55)
        self.assertIsNotNone(void)
        assert void is not None
        self.assertGreaterEqual(void.void_score, 0.55)
        self.assertEqual(void.dominant_deficit, "B")
        self.assertAlmostEqual(
            void.target_E + void.target_B + void.target_C + OBSERVER_SEAM,
            1.0000,
            places=5,
        )

    def test_void_rag_gate_blocks_ungrounded_prompt(self) -> None:
        gate = VoidRAGGate()
        # Evaluate a complex query with zero ingested context chunks
        directive = gate.evaluate_readiness(
            "Explain quantum hardware T1 thermal relaxation mitigation thresholds."
        )
        self.assertTrue(directive.is_gated)
        self.assertIsNotNone(directive.void)
        self.assertIn("quantum", directive.suggested_query)

    def test_encoder_vocabulary_progression(self) -> None:
        encoder = AISimplexEncoder()
        s1 = encoder.encode_step("Initial novel architecture concept with unique terms.")
        s2 = encoder.encode_step(
            "Initial novel architecture concept with unique terms.",
            reference_context=["Initial novel architecture concept with unique terms."],
            current_state=s1,
        )
        self.assertEqual(s2.total_conservation, 1.0000)
        self.assertGreater(s2.B, s1.B)  # Grounding increases on verified match


if __name__ == "__main__":
    unittest.main()
