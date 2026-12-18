3+1 Topological Seam AI Memory

An anomaly-preserving episodic memory store, epistemic void gate, and drift monitor for AI agents governed by a conserved 3+1 simplex (\(E + B + C + O = 1.0000\), where \(O = 0.0001\)).

Core Mathematical Rules

• Unity Conservation: \(E_d + B_d + C_d + O_d = 1.0000\) across all recursion depths.
• Homeostasis: \(E^* = B^* = C^* = 0.3333\) with irreducible observer seam \(O^* = 0.0001\).
• Shear Metric: \(\sqrt{(E-0.3333)^{2}+(B-0.3333)^{2}+(C-0.3333)^{2}}\).
• Hard Damping: Triggers when \(C > 0.40\) or \(B < 0.20\), applying a 0.65 damping factor toward 0.3333 while retaining pre-damped trajectories (pre_E, pre_B, pre_C).

Folder Structure

Show Code
Download diagram SVG

Verified Results

• Gap Detection (run_gap_detection.py): Catches 4 / 4 missing-fact traps (0.674–0.764 void score) with 0 false alarms on grounded queries in 1.15 ms, outperforming cosine search (2 / 4).
• Memory Retention (run_memory_retention.py): Preserves 3 / 3 buried safety constraints across 20 turns in 1.32 ms via shock pinning and depth-2 compression, compared to 0 / 3 for a 6-turn sliding window.

Quickstart

bash
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python main.py
PYTHONPATH=. python examples/live_agent_demo.py
PYTHONPATH=. python benchmarks/run_gap_detection.py
PYTHONPATH=. python benchmarks/run_memory_retention.py
Use code with caution.
