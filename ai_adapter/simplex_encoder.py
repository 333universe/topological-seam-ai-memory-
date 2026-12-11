"""
ai_adapter/simplex_encoder.py
Deterministic encoder mapping AI text and reasoning steps onto the 3+1 simplex.
"""
import re
from typing import Iterable, Set
from seam_core.core import ConservedSeamCore, SimplexState, EQUILIBRIUM_TARGET


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


class AISimplexEncoder:
    """Encodes text chunks and reasoning steps into conserved (E, B, C, O) states."""

    def __init__(self) -> None:
        self.core = ConservedSeamCore()
        self.seen_vocabulary: Set[str] = set()

    def encode_step(
        self,
        text: str,
        reference_context: Iterable[str] = (),
        current_state: SimplexState | None = None,
    ) -> SimplexState:
        """
        Maps an AI prompt, retrieved chunk, or draft response onto the 3+1 simplex:
        - E (Entropy / Change): Ratio of unseen tokens introducing new concepts.
        - B (Balance / Grounding): Overlap with verified reference context tokens.
        - C (Criticality / Efficiency): Information density and structural constraint load.
        """
        state = current_state or SimplexState()
        tokens = _tokenize(text)

        if not tokens:
            return state

        token_set = set(tokens)
        ref_tokens: Set[str] = set()
        for chunk in reference_context:
            ref_tokens.update(_tokenize(chunk))

        # 1. Measure Change (E): Novelty relative to session vocabulary
        novel_tokens = token_set - self.seen_vocabulary
        novelty_ratio = len(novel_tokens) / len(token_set)
        self.seen_vocabulary.update(token_set)

        # 2. Measure Balance (B): Factual grounding against reference context
        if ref_tokens:
            grounded_tokens = token_set & ref_tokens
            grounding_ratio = len(grounded_tokens) / len(token_set)
        else:
            # Neutral baseline when operating without external reference chunks
            grounding_ratio = EQUILIBRIUM_TARGET

        # 3. Measure Criticality / Efficiency (C): Lexical compression & constraint density
        unique_density = len(token_set) / len(tokens)
        length_pressure = min(1.0, len(tokens) / 250.0)
        criticality_ratio = 0.5 * unique_density + 0.5 * length_pressure

        # Compute deltas relative to current simplex position
        delta_e = (novelty_ratio - EQUILIBRIUM_TARGET) * 0.5
        delta_b = (grounding_ratio - EQUILIBRIUM_TARGET) * 0.5
        delta_c = (criticality_ratio - EQUILIBRIUM_TARGET) * 0.5

        return self.core.step(state, delta_e=delta_e, delta_b=delta_b, delta_c=delta_c)
