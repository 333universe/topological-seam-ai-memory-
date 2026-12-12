"""
ai_adapter/meta_context_store.py
Multi-scale episodic memory store for long-running AI sessions.
"""
from dataclasses import dataclass, field
from seam_core.meta import MetaPatternEngine, MetaSimplex
from .simplex_encoder import AISimplexEncoder
from .void_rag_gate import MemoryNode


@dataclass
class ContextSnapshot:
    """Active memory state passed into an LLM context window."""
    recent_nodes: list[MemoryNode]
    pinned_anomalies: list[MemoryNode]
    meta_summaries: list[MetaSimplex] = field(default_factory=list)


class MetaContextStore:
    """
    Compresses older conversation turns into scale_depth=2+ MetaSimplices
    while keeping high-shear shock nodes pinned in full detail.
    """

    def __init__(
        self,
        encoder: AISimplexEncoder | None = None,
        window_size: int = 6,
        compression_batch: int = 4,
    ) -> None:
        self.encoder = encoder or AISimplexEncoder()
        self.meta_engine = MetaPatternEngine()
        self.window_size = window_size
        self.compression_batch = compression_batch

        self.active_window: list[MemoryNode] = []
        self.pinned_shocks: list[MemoryNode] = []
        self.meta_archive: list[MetaSimplex] = []
        self._meta_counter = 0

    def add_turn(self, turn_id: str, text: str) -> MemoryNode:
        """Ingests a new conversation turn and triggers renormalization when full."""
        refs = [n.text for n in self.active_window[-4:]]
        state = self.encoder.encode_step(text, reference_context=refs)
        node = MemoryNode(node_id=turn_id, text=text, state=state)

        self.active_window.append(node)

        # Pin high-shear shock turns so critical edge cases are never lost
        if state.in_shock or state.seam_shear > 0.18:
            self.pinned_shocks.append(node)

        if len(self.active_window) > self.window_size:
            self._compress_oldest_batch()

        return node

    def _compress_oldest_batch(self) -> None:
        batch = self.active_window[: self.compression_batch]
        self.active_window = self.active_window[self.compression_batch :]

        self._meta_counter += 1
        meta_id = f"meta_depth2_{self._meta_counter}"
        meta_block = self.meta_engine.renormalize(
            meta_id=meta_id,
            states=[n.state for n in batch],
            target_depth=2,
        )
        self.meta_archive.append(meta_block)

    def get_context_snapshot(self) -> ContextSnapshot:
        """Returns the bounded, anomaly-preserving memory footprint for inference."""
        return ContextSnapshot(
            recent_nodes=list(self.active_window),
            pinned_anomalies=list(self.pinned_shocks),
            meta_summaries=list(self.meta_archive),
        )
