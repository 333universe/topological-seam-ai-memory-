"""
ai_adapter/simplex_encoder.py
Deterministic encoder mapping AI text and reasoning steps onto the 3+1 simplex.
"""
import re
from typing import Iterable, Set
from seam_core.core import ConservedSeamCore, SimplexState, EQUILIBRIUM_TARGET

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "as", "into", "when", "what", "how",
    "does", "do", "that", "this", "it", "and", "or", "be", "can", "will",
}

EMPIRICAL_MARKERS = {
    "exact", "verified", "percentage", "sla", "millisecond", "latency",
    "maximum", "minimum", "threshold", "limit", "voltage", "bounds",
    "benchmark", "benchmarks", "documented", "exceeds", "under",
}


def _tokenize(text: str) -> list[str]:
    raw = re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())
    return [t for t in raw if t not in STOP_WORDS and len(t) > 1]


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
        state = current_state or SimplexState()
        tokens = _tokenize(text)

        if not tokens:
            return state

        token_set = set(tokens)
        ref_tokens: Set[str] = set()
        for chunk in reference_context:
            ref_tokens.update(_tokenize(chunk))

        # 1. Measure Change (E): Content-word novelty
        novel_tokens = token_set - self.seen_vocabulary
        novelty_ratio = len(novel_tokens) / len(token_set)
        self.seen_vocabulary.update(token_set)

        # 2. Measure Balance (B): Grounding minus unverified empirical/numeric demands
        unverified_demands = {
            t for t in token_set
            if (t in EMPIRICAL_MARKERS or t.isdigit()) and t not in ref_tokens
        }
        demand_penalty = len(unverified_demands) / len(token_set)

        if ref_tokens:
            grounded_tokens = token_set & ref_tokens
            raw_grounding = len(grounded_tokens) / len(token_set)
            grounding_ratio = max(0.01, raw_grounding - (0.85 * demand_penalty))
        else:
            grounding_ratio = max(0.01, EQUILIBRIUM_TARGET - demand_penalty)

        # 3. Measure Criticality / Efficiency (C): Lexical compression & constraint pressure
        

        delta_e = (novelty_ratio - EQUILIBRIUM_TARGET) * 0.75
        delta_b = (grounding_ratio - EQUILIBRIUM_TARGET) * 0.75
        delta_c = (criticality_ratio - EQUILIBRIUM_TARGET) * 0.60
        # 3. Measure Criticality / Efficiency (C): Lexical compression & constraint pressure
        # 3. Measure Criticality / Efficiency (C): Lexical compression & constraint pressure
        unique_density = len(token_set) / len(tokens)
        criticality_ratio = 0.35 * unique_density + 0.65 * min(1.0, demand_penalty * 2.0)

        delta_e = (novelty_ratio - EQUILIBRIUM_TARGET) * 0.75
        delta_b = (grounding_ratio - EQUILIBRIUM_TARGET) * 0.75
        delta_c = (criticality_ratio - EQUILIBRIUM_TARGET) * 0.60

        return self.core.step(state, delta_e=delta_e, delta_b=delta_b, delta_c=delta_c)
    
