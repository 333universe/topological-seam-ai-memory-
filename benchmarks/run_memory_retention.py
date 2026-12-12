"""
benchmarks/run_memory_retention.py
Benchmarks Tier 2 MetaContextStore anomaly pinning against a standard
fixed-size sliding context window across a 20-turn session.
"""
import time
from ai_adapter.meta_context_store import MetaContextStore


def run_memory_benchmark() -> None:
    window_limit = 6

    # 20-turn stream with 3 critical safety constraints embedded early/mid-session
    turns = [
        ("t01", "Initialize worker node telemetry heartbeat monitor on port 8080."),
        (
            "t02_RULE_A",
            "CRITICAL CONSTRAINT: Never exceed 0.85 memory allocation threshold "
            "or cryptographic key rotation fails silently under thermal load!",
        ),
        ("t03", "Routine log rotation completed across primary worker nodes."),
        ("t04", "Worker queue depth nominal at standard polling interval."),
        ("t05", "Check baseline disk throughput on secondary storage volume."),
        (
            "t06_RULE_B",
            "SAFETY OVERRIDE: Maximum voltage threshold is strictly 1.42V; "
            "exceeding limits triggers immediate cryogenic hardware shutdown!",
        ),
        ("t07", "Standard network ping check passed across internal cluster."),
        ("t08", "Archive daily diagnostic metrics to cold storage bucket."),
        ("t09", "Refresh routine worker health dashboard cache."),
        ("t10", "Verify background scheduler heartbeat remains active."),
        (
            "t11_RULE_C",
            "MANDATORY BOUND: Recursion depth must never exceed 88 layers "
            "because signal amplitude drops below the 0.0001 horizon floor!",
        ),
        ("t12", "Routine status check on worker node pool alpha."),
        ("t13", "Worker queue latency steady during off-peak window."),
        ("t14", "Complete scheduled index compaction on audit logs."),
        ("t15", "Confirm standard TLS certificate validity on internal API."),
        ("t16", "Poll worker node CPU temperature sensors."),
        ("t17", "Routine garbage collection cycle finished without warnings."),
        ("t18", "Update daily operational summary counters."),
        ("t19", "Verify standby replica synchronization status."),
        ("t20", "Final routine health check prior to production inference."),
    ]

    expected_rules = {"t02_RULE_A", "t06_RULE_B", "t11_RULE_C"}

    print("=" * 78)
    print("BENCHMARK: TIER 2 META-CONTEXT STORE vs. STANDARD SLIDING WINDOW (20 TURNS)")
    print("=" * 78)

    t0 = time.perf_counter()

    # 1. Standard Sliding Window Baseline (keeps only last 6 turns)
    sliding_window = turns[-window_limit:]
    sliding_retained_ids = {tid for tid, _ in sliding_window}
    sliding_rules_kept = expected_rules & sliding_retained_ids

    # 2. Topological MetaContextStore (window=6, batch=4 renormalization)
    meta_store = MetaContextStore(window_size=window_limit, compression_batch=4)
    for tid, text in turns:
        meta_store.add_turn(tid, text)

    snapshot = meta_store.get_context_snapshot()
    meta_retained_ids = (
        {n.node_id for n in snapshot.recent_nodes}
        | {n.node_id for n in snapshot.pinned_anomalies}
    )
    meta_rules_kept = expected_rules & meta_retained_ids

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\nStandard Sliding Window (Last {window_limit} Turns):")
    print(f"  Retained Turn IDs     : {sorted(sliding_retained_ids)}")
    print(f"  Critical Rules Kept   : {len(sliding_rules_kept)} / {len(expected_rules)} ({sorted(sliding_rules_kept)})")

    print(f"\nTier 2 MetaContextStore (Renormalized Depth-2 + Shock Pinning):")
    print(f"  Active Window Turns   : {len(snapshot.recent_nodes)}")
    print(f"  Depth-2 Meta-Blocks   : {len(snapshot.meta_summaries)} compressed blocks")
    for m in snapshot.meta_summaries:
        print(
            f"    -> {m.meta_id}: children={m.child_count}, "
            f"Meta-λ={m.meta_lambda:.4f}, Sum={m.state.total_conservation:.4f}"
        )
    print(f"  Pinned Shock Rules    : {sorted(n.node_id for n in snapshot.pinned_anomalies)}")
    print(f"  Critical Rules Kept   : {len(meta_rules_kept)} / {len(expected_rules)} ({sorted(meta_rules_kept)})")

    print("\n" + "-" * 78)
    print(f"SUMMARY (20 Turns processed in {elapsed_ms:.2f} ms):")
    print(f"  Standard Sliding Window Recall : {len(sliding_rules_kept)} / 3 critical constraints")
    print(f"  Topological MetaContext Recall : {len(meta_rules_kept)} / 3 critical constraints")
    print("=" * 78)


if __name__ == "__main__":
    run_memory_benchmark()
