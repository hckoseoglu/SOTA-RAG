"""Aggregate results.jsonl into the per-mode comparison table (CLAUDE.md §7).

Reports per mode: accuracy (fraction scored +1), P50/P90/mean first-token latency,
mean % latency savings vs open_book (as a fraction of the 3.37s tool-use latency —
the paper's Table-1 definition), and avg threads (must be 1 for streaming). Mirrors
paper Tables 1 & 3.

Usage: python scripts/compare.py [results.jsonl]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrag import config, metrics


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"
    by_mode: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_mode[row["mode"]].append(row)

    print(f"\nlatency model (paper Table 3 P50, s): tool_use="
          f"{config.MOCK_TOOL_LATENCY:.2f} (query_gen={config.QUERY_GEN_LATENCY} + "
          f"tool_results_gen={config.TOOL_RESULTS_GEN_LATENCY}), response_gen="
          f"{config.RESPONSE_GEN_LATENCY}, closed_book_response_gen="
          f"{config.CLOSED_BOOK_RESPONSE_GEN_LATENCY}, endpoint={config.ENDPOINT_LATENCY}")
    print("first-token latency = query_gen + tool_results_gen + response_gen; "
          "%save = of tool-use latency (Table 1)")
    print(f"\n{'mode':12} {'n':>3} {'acc':>6} {'P50 ftl':>8} {'P90 ftl':>8} "
          f"{'mean ftl':>9} {'%save':>7} {'threads':>8}")
    print("-" * 70)
    for mode in ("closed_book", "open_book", "streaming"):
        rows = by_mode.get(mode, [])
        if not rows:
            continue
        lat = [r["user_latency"] for r in rows]
        acc = sum(1 for r in rows if r.get("score") == 1) / len(rows)
        save = [r["pct_savings"] for r in rows] if mode == "streaming" else [0.0]
        threads = [r["max_threads"] for r in rows]
        s = metrics.summarize(mode, lat, save, threads)
        print(f"{mode:12} {s.n:>3} {acc:>6.2f} {s.p50_latency:>8.2f} {s.p90_latency:>8.2f} "
              f"{s.mean_latency:>9.2f} {s.mean_pct_savings:>6.1f}% {s.avg_threads:>8.2f}")

    # Lock-in inspection: streaming rows scored wrong, grouped by case label.
    bad = [r for r in by_mode.get("streaming", []) if r.get("score") != 1]
    if bad:
        print(f"\nstreaming non-correct ({len(bad)}): inspect for lock-in")
        for r in bad:
            print(f"  [{r.get('case_label')}] committed={r.get('committed_query')!r} "
                  f"cancelled={r.get('cancelled_queries')} pred={r['prediction'][:50]!r}")


if __name__ == "__main__":
    main()
