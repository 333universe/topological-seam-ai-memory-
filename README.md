# topological-seam-ai-memory-
topological-seam-ai-memory 

# 3+1 Topological Seam AI Memory & Epistemic Gap Finder

An anomaly-preserving episodic memory store, epistemic gap finder (`H2` void gating), and inference-time drift guardrail for AI systems—governed by a conserved **3+1 barycentric simplex** (`E + B + C + O = 1.0000`, where `O = 0.0001` acts as the irreducible structural Seam boundary).

## Core Mathematical Laws (`ConservedSeamCore`)

Every prompt, context chunk, and reasoning step is projected onto a scale-invariant `3+1` simplex summing strictly to unity:

\[E_d + B_d + C_d + O_d = 1.0000\]

* **Homeostatic Equilibrium:** \(E^* = B^* = C^* = 0.3333\) (Entropy/Novelty E, Balance/Grounding B, Criticality/Structure C) with irreducible Observer Seam \(O^* = 0.0001\).
* **Displacement Metric (`seam_shear`):** \(\sqrt{(E - 0.3333)^2 + (B - 0.3333)^2 + (C - 0.3333)^2}\).
* **Hard Stabilization (`MODE_A_HARD_STABILIZE`):** Triggers when C > 0.40 or B < 0.20, applying a `0.65` damping factor toward `0.3333` while preserving pre-damped trajectories (`pre_E, pre_B, pre_C`) for exact topological void detection.

## Repository Architecture

```text
topological-seam-ai-memory/
├── seam_core/
│   ├── __init__.py
│   ├── core.py                 # Conserved 3+1 simplex (E + B + C + O = 1.0000) & seam_shear
│   ├── topology.py             # Persistent homology (H0, H1, H2) & void coordinate solver
│   └── meta.py                 # Tier 2 MetaPatternEngine (scale_depth=2+ renormalization)
├── ai_adapter/
│   ├── __init__.py
│   ├── simplex_encoder.py      # Deterministic encoder mapping text onto (E, B, C, O)
│   ├── void_rag_gate.py        # H2 void detector that gates generation & queries gaps
│   ├── meta_context_store.py   # Anomaly-preserving episodic memory for long AI sessions
│   └── drift_monitor.py        # Inference-time in_shock detector & trajectory stabilizer
├── benchmarks/
│   ├── run_gap_detection.py    # H2 void-gated retrieval vs. standard cosine vector RAG
│   └── run_memory_retention.py # Tier 2 Meta-Simplex compression vs. sliding window
├── tests/
│   └── test_foundation.py      # Unit tests for 1.0000 conservation, damping & H2 gating
├── main.py                     # End-to-end CLI demo running memory compression & void gating
├── LICENSE
└── README.md
```

## Verified Benchmarks

| Benchmark Suite | Baseline | Topological Seam Engine | Key Result |
| --- | --- | --- | --- |
| **1. Epistemic Gap Detection** (`run_gap_detection.py`) | Standard Cosine RAG (`2 / 4` traps caught) | `VoidRAGGate` (`H2 >= 0.55`) | **4 / 4 missing-fact traps caught** (`0.674–0.764` void tension); `0` false positives on grounded control (`0.000`) in **1.15 ms**. |
| **2. Long-Horizon Memory Retention** (`run_memory_retention.py`) | 6-Turn Sliding Window (`0 / 3` rules kept) | Tier 2 `MetaContextStore` (`depth=2`) | **3 / 3 critical safety constraints retained** across 20 turns via shock pinning + `MetaSimplex` compression in **1.32 ms**. |

## Quickstart

```bash
# Run foundation unit tests
PYTHONPATH=. python -m unittest discover -s tests -v

# Run end-to-end epistemic void & memory demo
PYTHONPATH=. python main.py

# Run benchmarks
PYTHONPATH=. python benchmarks/run_gap_detection.py
PYTHONPATH=. python benchmarks/run_memory_retention.py
```

