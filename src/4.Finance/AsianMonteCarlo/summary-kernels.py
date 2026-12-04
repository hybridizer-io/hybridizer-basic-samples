#!/usr/bin/env python3
"""Read the GPU trace separately from unprofiled wall times."""
from pathlib import Path
import re
import statistics
import sys

def main(folder):
    folder = Path(folder)
    sizes = sorted(int(p.stem.rsplit("-", 1)[1]) for p in folder.glob("kernel-native-*.tsv"))
    if not sizes:
        raise SystemExit("No CUPTI traces found.")
    print("       Paths  Native CUDA (ms)     Hybridizer CUDA (ms)      Diff (Hyb/native - 1)")
    for n in sizes:
        vals = {}
        for mode, pattern in (("native", r"mc_native_kernel"), ("hybridizer", r"Price")):
            raw = (folder/f"kernel-{mode}-{n}.tsv").read_text().splitlines()
            if any(row.startswith(("MC_TRACE_ERROR", "MC_TRACE_DROP")) for row in raw):
                raise SystemExit(f"Incomplete CUPTI trace: {mode}, {n} paths.")
            entries = []
            for row in raw:
                if row.startswith("MC_KERNEL\t"):
                    _, duration, name = row.split("\t", 2)
                    if re.search(pattern, name, flags=re.IGNORECASE):
                        entries.append(int(duration))
            if len(entries) != 14:
                raise SystemExit(f"Expected 14 kernel launches, found {len(entries)}: {mode}, {n} paths.")
            vals[mode] = statistics.median(entries[3:]) / 1e6
        native, hybridizer = vals["native"], vals["hybridizer"]
        print(f"{n:>12} {native:>17.6f} {hybridizer:>24.6f} {(hybridizer/native-1)*100:>+22.2f}%")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
