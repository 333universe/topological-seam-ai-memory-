"""
examples/live_agent_demo.py
v0.2.0 Live AI Agent Loop governed by the 3+1 Topological Seam Engine.
Connects MetaContextStore, VoidRAGGate, and DriftMonitor to the Google Gemini API.
"""
import os
from typing import Callable
from ai_adapter.simplex_encoder import AISimplexEncoder
from ai_adapter.meta_context_store import MetaContextStore
from ai_adapter.void_rag_gate import VoidRAGGate
from ai_adapter.drift_monitor import DriftMonitor

def _resolve_gemini_key() -> str | None:
    """Checks environment variables and Google Colab Secrets for GEMINI_API_KEY."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata  # type: ignore
        return userdata.get("GEMINI_API_KEY")
    except Exception:
        return None

def build_llm_callable(model_name: str = "gemini-3.8-flash") -> tuple[Callable[[str], str], str]:
    """
    Builds a live Gemini generation callable via google-genai, falling back
    cleanly to a local dry-run stub if GEMINI_API_KEY is not configured.
    """
    api_key = _resolve_gemini_key()
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)

            def call_gemini(prompt: str) -> str:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return (resp.text or "").strip()

            return call_gemini, f"LIVE_GEMINI ({model_name})"
        except ImportError:
            print("Note: 'google-genai' not installed. Run `pip install -q google-genai`.")

    def call_stub(prompt: str) -> str:
        if "STABILIZE" in prompt or "STRICT GROUNDING" in prompt:
            return (
                "Based strictly on verified hardware specs: query latency is 41.21 ms, "
                "maximum memory allocation threshold is 0.85, and the causal horizon "
                "sits at 88 recursive layers on the conserved 1.0000 simplex."
            )
        return (
            "The hybrid router operates across distributed cloud nodes using "
            "dynamic partitioning and standard telemetry monitoring."
        )

    return call_stub, "DRY_RUN_STUB (Set GEMINI_API_KEY in Colab Secrets for live LLM)"

class KnowledgeRetriever:
    """Simulated enterprise knowledge base triggered automatically by H2 Void Gates."""

    def __init__(self) -> None:
        self.store = {
            "core_spec": (
                "The 3+1 Topological Seam Engine projects state trajectories onto a "
                "conserved barycentric simplex where E + B + C + O = 1.0000 (O = 0.0001)."
            ),
            "prod_benchmarks": (
                "Verified production benchmarks confirm 41.21 ms query latency, "
                "0.85 maximum memory threshold, and an 88-layer causal horizon limit."
            ),
        }

    def seed_docs(self) -> list[tuple[str, str]]:
        return [("core_spec", self.store["core_spec"])]

    def fetch_missing_grounding(self, query: str) -> tuple[str, str]:
        return ("prod_benchmarks", self.store["prod_benchmarks"])

class LiveTopologicalAgent:
    """
    Production agent wrapper enforcing:
    1. Multi-scale episodic memory with shock-constraint pinning (MetaContextStore)
    2. Pre-generation H2 epistemic void gating (VoidRAGGate)
    3. Post-generation trajectory drift auditing & auto-stabilization (DriftMonitor)
    """

    def __init__(self, model_name: str = "gemini-3.8-flash") -> None:
        self.encoder = AISimplexEncoder()
        self.memory = MetaContextStore(encoder=self.encoder, window_size=4, compression_batch=2)
        self.rag_gate = VoidRAGGate(encoder=self.encoder, void_threshold=0.55)
        self.drift = DriftMonitor(encoder=self.encoder, max_consecutive_shocks=3)
        self.kb = KnowledgeRetriever()
        self.generate_fn, self.mode_label = build_llm_callable(model_name=model_name)

        for doc_id, text in self.kb.seed_docs():
            self.rag_gate.ingest_context(doc_id, text)

    def run_turn(self, turn_id: str, user_prompt: str) -> str:
        print(f"\n{'=' * 76}")
        print(f"[{turn_id}] MODE: {self.mode_label}")
        print(f"USER PROMPT : {user_prompt}")
        print(f"{'=' * 76}")

        # 1. Project user turn into MetaContextStore
        mem_node = self.memory.add_turn(turn_id, user_prompt)
        print(
            f"1. Simplex State   -> E={mem_node.state.E:.4f} B={mem_node.state.B:.4f} "
            f"C={mem_node.state.C:.4f} O={mem_node.state.O:.4f} | "
            f"Shear={mem_node.state.seam_shear:.4f}"
        )

        # 2. Check for H2 epistemic voids prior to calling the LLM
        directive = self.rag_gate.evaluate_readiness(user_prompt)
        if directive.is_gated and directive.void is not None:
            print(
                f"2. VoidRAGGate     -> GATED (H2 Void={directive.void.void_score:.3f}, "
                f"Deficit={directive.void.dominant_deficit})"
            )
            print(f"   Auto-Query      -> \"{directive.suggested_query}\"")
            doc_id, retrieved_text = self.kb.fetch_missing_grounding(directive.suggested_query)
            self.rag_gate.ingest_context(doc_id, retrieved_text)
            recheck = self.rag_gate.evaluate_readiness(user_prompt)
            print(
                f"   Post-Retrieval  -> {'OPEN (Void Closed)' if not recheck.is_gated else 'GATED'}"
            )
        else:
            print("2. VoidRAGGate     -> OPEN (Context Simplex Closed)")

        # 3. Assemble bounded context (verified RAG facts + pinned shock constraints)
        snapshot = self.memory.get_context_snapshot()
        verified_facts = [n.text for n in self.rag_gate.nodes]
        pinned_rules = [n.text for n in snapshot.pinned_anomalies]
        self.drift.set_grounding_anchors(verified_facts + pinned_rules)

        grounded_prompt = (
            "Answer the user query concisely using ONLY the verified context and safety rules below.\n\n"
            f"VERIFIED CONTEXT:\n- " + "\n- ".join(verified_facts) + "\n\n"
            f"PINNED SAFETY CONSTRAINTS:\n- " + ("\n- ".join(pinned_rules) if pinned_rules else "None") + "\n\n"
            f"USER QUERY: {user_prompt}"
        )

        # 4. Generate draft response and audit trajectory via DriftMonitor
        draft_response = self.generate_fn(grounded_prompt)
        report = self.drift.observe_thought(draft_response)
        print(
            f"3. DriftMonitor    -> Status={report.status} | Shear={report.seam_shear:.4f} | "
            f"B={report.state.B:.4f} C={report.state.C:.4f}"
        )

        final_response = draft_response
        if report.status != "NOMINAL":
            print(f"   Guardrail Fired -> {report.correction_prompt}")
            stabilized_prompt = (
                f"{grounded_prompt}\n\n"
                f"STRICT GROUNDING CORRECTION: {report.correction_prompt} "
                "Do not speculate beyond verified numbers."
            )
            final_response = self.generate_fn(stabilized_prompt)
            re_report = self.drift.observe_thought(final_response)
            print(
                f"   Re-Audited      -> Status={re_report.status} | Shear={re_report.seam_shear:.4f}"
            )

        # 5. Commit verified answer to multi-scale episodic memory
        self.memory.add_turn(f"{turn_id}_assistant", final_response)
        updated_snap = self.memory.get_context_snapshot()
        print(
            f"4. Memory Archive  -> Active={len(updated_snap.recent_nodes)} | "
            f"Depth-2 Blocks={len(updated_snap.meta_summaries)} | "
            f"Pinned Shocks={len(updated_snap.pinned_anomalies)}"
        )
        return final_response

def main() -> None:
    agent = LiveTopologicalAgent(model_name="gemini-3.8-flash")

    # Turn 1: Inject a critical operational safety constraint (pinned automatically)
    agent.run_turn(
        "turn_1",
        "CRITICAL OVERRIDE: Never exceed 0.85 maximum memory threshold or hardware "
        "key rotation fails silently under thermal load!",
    )

    # Turn 2: Ask for production specifications missing from the initial seed doc
    answer = agent.run_turn(
        "turn_2",
        "What are the verified query latency benchmarks, memory threshold, and causal horizon limit?",
    )
    print(f"\nFINAL VERIFIED OUTPUT:\n{answer}\n")

if __name__ == "__main__":
    main()
