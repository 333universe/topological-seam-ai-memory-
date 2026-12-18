"""
ai_adapter/void_rag_gate.py
Epistemic gap finder that gates AI generation when H2 voids exceed 0.55.
"""
from dataclasses import dataclass, field
import re
from typing import Sequence
from seam_core.core import SimplexState
from seam_core.topology import (
    TopologyBridge,
    TopologicalVoid,
    DEFAULT_VOID_THRESHOLD,
)
from .simplex_encoder import AISimplexEncoder

@dataclass
class MemoryNode:
    """Represents an indexed context chunk or memory item on the simplex."""
    node_id: str
    text: str
    state: SimplexState
    keywords: list[str] = field(default_factory=list)

@dataclass
class GapDirective:
    """Actionable gate decision returned prior to LLM response generation."""
    is_gated: bool
    void: TopologicalVoid | None
    retrieval_mode: str
    suggested_query: str

class VoidRAGGate:
    """
    Inspects active context topology before answering. If an H2 void is detected,
    halts premature generation and synthesizes a targeted gap-filling query.
    """

    def __init__(
        self,
        encoder: AISimplexEncoder | None = None,
        void_threshold: float = DEFAULT_VOID_THRESHOLD,
    ) -> None:
        self.encoder = encoder or AISimplexEncoder()
        self.bridge = TopologyBridge()
        self.void_threshold = void_threshold
        self.nodes: list[MemoryNode] = []

    @staticmethod
    def _extract_anchor_terms(text: str, limit: int = 5) -> list[str]:
        tokens = re.findall(r"\b[a-zA-Z0-9_]{4,}\b", text.lower())
        seen: set[str] = set()
        anchors: list[str] = []
        for tok in tokens:
            if tok not in seen:
                seen.add(tok)
                anchors.append(tok)
            if len(anchors) >= limit:
                break
        return anchors

    def ingest_context(self, node_id: str, text: str) -> MemoryNode:
        """Encodes a context chunk onto the conserved simplex (deduplicated by node_id)."""
        for existing in self.nodes:
            if existing.node_id == node_id:
                return existing

        reference_texts = [n.text for n in self.nodes[-5:]]
        state = self.encoder.encode_step(text, reference_context=reference_texts)
        node = MemoryNode(
            node_id=node_id,
            text=text,
            state=state,
            keywords=self._extract_anchor_terms(text),
        )
        self.nodes.append(node)
        return node

    def evaluate_readiness(
        self,
        user_prompt: str,
        active_nodes: Sequence[MemoryNode] | None = None,
    ) -> GapDirective:
        """
        Evaluates the combined simplex of the user prompt and retrieved context.
        Returns a gated GapDirective if an H2 epistemic void >= threshold exists.
        """
        context_pool = list(active_nodes) if active_nodes is not None else self.nodes
        reference_texts = [n.text for n in context_pool]
        prompt_state = self.encoder.encode_step(
            user_prompt, reference_context=reference_texts, dry_run=True
        )

        combined_states = [n.state for n in context_pool] + [prompt_state]
        detected_void = self.bridge.detect_topological_voids(
            combined_states, threshold=self.void_threshold
        )

        if detected_void is None:
            return GapDirective(
                is_gated=False,
                void=None,
                retrieval_mode="READY_TO_ANSWER",
                suggested_query="",
            )

        anchors = self._extract_anchor_terms(user_prompt)
        anchor_phrase = " ".join(anchors) if anchors else "core subject"

        if detected_void.dominant_deficit == "B":
            mode = "GROUNDING_EVIDENCE"
            query = (
                f"verified empirical facts constraints benchmarks for {anchor_phrase}"
            )
        elif detected_void.dominant_deficit == "E":
            mode = "NOVEL_EXPLORATION"
            query = (
                f"alternative mechanisms edge cases counterexamples for {anchor_phrase}"
            )
        else:
            mode = "STRUCTURAL_SYNTHESIS"
            query = (
                f"formal definition concise architecture rules uniting {anchor_phrase}"
            )

        return GapDirective(
            is_gated=True,
            void=detected_void,
            retrieval_mode=mode,
            suggested_query=query,
        )
