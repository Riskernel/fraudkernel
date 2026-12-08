"""Time the simulator. Usage: python scripts/bench_sim.py --n 1000000 [--scenario NAME]

Prints one line per scenario and a final ``METRIC sim_1m_seconds=<worst seconds>`` line.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import fraudkernel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--scenario", default=None, help="one scenario; default: all four")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="also write the timings to this JSON file (e.g. results/timing_1m.json)")
    a = ap.parse_args()
    names = [a.scenario] if a.scenario else list(fraudkernel.list_scenarios())
    worst = 0.0
    seconds: dict[str, float] = {}
    for name in names:
        t0 = time.perf_counter()
        df = fraudkernel.make(name, seed=a.seed, n_events=a.n)
        dt = time.perf_counter() - t0
        worst = max(worst, dt)
        seconds[name] = round(dt, 2)
        print(f"{name:20s} n={len(df):>9,d} fraud={df['is_fraud'].mean():.4f} seconds={dt:.2f}")
    print(f"METRIC sim_1m_seconds={worst:.2f}")
    if a.json:
        record = {
            "n_events": a.n,
            "seed": a.seed,
            "seconds_per_scenario": seconds,
            "worst_seconds": round(worst, 2),
            "machine": {
                "python": platform.python_version(),
                "cpus": os.cpu_count(),
                "load_avg_1m_at_start": round(os.getloadavg()[0], 1),
                "system": platform.platform(),
            },
            "note": "wall-clock, machine dependent; one run, fraudkernel.make only (no features or model)",
        }
        Path(a.json).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
