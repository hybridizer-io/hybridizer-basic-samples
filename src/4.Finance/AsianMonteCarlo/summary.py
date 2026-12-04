#!/usr/bin/env python3
"""Verify comparable results and summarize raw benchmark rows."""
import csv
import math
import statistics as stat
import sys
from collections import defaultdict

def main(file):
    groups = defaultdict(list)
    with open(file, newline="") as stream:
        for row in csv.DictReader(stream):
            groups[int(row["paths"]), int(row["blocks"]), int(row["threads"])].append(row)
    if not groups:
        raise SystemExit("No benchmark measurements found.")
    modes = ("cpu", "hybridizer", "native")
    print("Paths       Blocks Threads        C# CPU       Hybridizer CUDA   Native CUDA    Hyb vs native")
    print("                                   Median end-to-end times in ms (lower is better)")
    for (n, blocks, threads), rows in sorted(groups.items()):
        ref = next((r for r in rows if r["mode"] == "cpu"), None)
        if ref is None or {r["mode"] for r in rows} != set(modes):
            raise SystemExit(f"Missing benchmark variants for {n} paths.")
        for row in rows:
            for field in ("price", "stderr"):
                if not math.isclose(float(row[field]), float(ref[field]), rel_tol=1e-10, abs_tol=1e-11):
                    raise SystemExit(f"{field} mismatch: {row} (CPU reference: {ref[field]})")
        vals = {m: [float(r["end_to_end_ms"]) for r in rows if r["mode"] == m] for m in modes}
        cpu, hyb, native = (stat.median(vals[m]) for m in modes)
        if min(cpu, hyb, native) <= 0 or not all(math.isfinite(x) for v in vals.values() for x in v):
            raise SystemExit(f"Invalid timing data for {n} paths.")
        print(f"{n:>10} {blocks:>7} {threads:>7} {cpu:>15.4f} {hyb:>18.4f} {native:>13.4f} {(hyb/native-1)*100:>+13.2f}%")
        print(f"  Price {float(ref['price']):.8f} ± {1.96*float(ref['stderr']):.8f} (approx. 95% CI); CPU/Hyb {cpu/hyb:.2f}×; CPU/native {cpu/native:.2f}×")

if __name__ == "__main__":
    main(sys.argv[1])
