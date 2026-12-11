# topological-seam-ai-memory-
topological-seam-ai-memory 


ASCII
topological-seam-ai-memory/
├── seam_core/
│   ├── __init__.py
│   ├── core.py                 # Conserved 3+1 simplex (E + B + C + O = 1.0000) & seam_shear
│   ├── dual_node.py            # Object-arrangement slicing & DualNode graph management
│   ├── topology.py             # Persistent homology (H0, H1, H2) & void coordinate solver
│   └── meta.py                 # Tier 2 MetaPatternEngine (scale_depth=2+ renormalization)
├── ai_adapter/
│   ├── __init__.py
│   ├── simplex_encoder.py      # Maps prompts, context chunks & outputs into (E, B, C, O)
│   ├── void_rag_gate.py        # H2 void detector that triggers targeted gap-filling queries
│   ├── meta_context_store.py   # Anomaly-preserving episodic memory for long AI sessions
│   └── drift_monitor.py        # Inference-time in_shock detector & trajectory stabilizer
├── benchmarks/
│   ├── run_gap_detection.py    # H2 void-gated retrieval vs. standard cosine vector RAG
│   └── run_memory_retention.py # Meta-Simplex compression vs. standard rolling summaries
├── examples/
│   └── agent_loop_demo.py      # Minimal wrapper around a multi-step LLM reasoning loop
├── tests/
│   ├── test_conservation.py    # Verifies strict 1.0000 simplex unity across all AI encoders
│   └── test_void_gating.py     # Validates exact (target_E, target_B, target_C) localization
├── main.py                     # End-to-end CLI demo running ingestion, void check & compression
├── pyproject.toml              # Package metadata & lightweight dependencies (NumPy/SciPy)
└── README.md                   # Architecture overview, equations & benchmark results
