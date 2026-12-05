"""Print the results as a markdown table (means over seeds, min to max in brackets).

python scripts/summarize.py <results.json> [tests|tests_qat]   (post-training INT8, or quantization-aware training)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "eurosat_results.json"
key = sys.argv[2] if len(sys.argv) > 2 else "tests"
res = json.loads(src.read_text())
REG = [("home", "Home (West, held out)"), ("central", "Central Europe"), ("east", "Eastern Europe")]
VAR = [("all13", "All 13 bands"), ("rgb", "Visible bands")]

def agg(v, r, f):
    vals = [f(run[key][r]) for run in res["runs"] if run["variant"] == v and r in run.get(key, {})]
    vals = [x for x in vals if x is not None]
    return np.mean(vals), np.min(vals), np.max(vals)

print("| Bands | Region | Patches | FP32 accuracy | INT8 accuracy | Change (points) | Predictions changed | Expected from confidence |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for v, vl in VAR:
    for r, rl in REG:
        n = res["summary"].get(r)
        a = agg(v, r, lambda t: t["fp32_acc"] * 100)
        b = agg(v, r, lambda t: t["int8_acc"] * 100)
        d = agg(v, r, lambda t: (t["int8_acc"] - t["fp32_acc"]) * 100)
        fl = agg(v, r, lambda t: t["flip_rate"] * 100)
        ex = agg(v, r, lambda t: None if t.get("expected_flip_from_home_confidence") is None else t["expected_flip_from_home_confidence"] * 100)
        print(f"| {vl} | {rl} | {n:,} | {a[0]:.1f}% | {b[0]:.1f}% | {d[0]:+.1f} ({d[1]:+.1f} to {d[2]:+.1f}) | {fl[0]:.1f}% ({fl[1]:.1f}–{fl[2]:.1f}) | {ex[0]:.1f}% |")
runs = res["runs"]
print("\nsize MB fp32/int8:", np.mean([r["size_mb_fp32"] for r in runs]), np.mean([r["size_mb_int8"] for r in runs]))
print("cpu ms fp32/int8 (east):", np.mean([r[key]["east"]["cpu_ms_fp32"] for r in runs]), np.mean([r[key]["east"]["cpu_ms_int8"] for r in runs]))
