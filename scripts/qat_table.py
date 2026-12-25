"""Print the README table for the QAT check: means over seeds, with the seed range in brackets.

python scripts/qat_table.py results/qat_cpu_check_13b_3seeds.json
"""
import json
import sys

import numpy as np

res = json.load(open(sys.argv[1]))
runs = [r for r in res["runs"] if r["variant"] == "all13"]
classes = res["summary"]["classes"]
print(f"seeds {[r['seed'] for r in runs]}")


def stat(vals, pct=True, signed=False):
    v = np.array(vals) * (100 if pct else 1)
    fmt = "{:+.1f}" if signed else "{:.1f}"
    s = fmt.format(v.mean())
    return s if len(v) == 1 else f"{s} ({fmt.format(v.min())} to {fmt.format(v.max())})"


for reg, label in [("home", "Home (West, held out)"), ("central", "Central Europe"), ("east", "Eastern Europe")]:
    p = [r["tests"][reg] for r in runs]
    q = [r["tests_qat"][reg] for r in runs]
    print(f"| {label} | {p[0]['n']:,} | {stat([x['fp32_acc'] for x in p])}% | "
          f"{stat([x['int8_acc'] for x in p])}% ({stat([x['int8_acc'] - x['fp32_acc'] for x in p], signed=True)}) | "
          f"{stat([x['int8_acc'] for x in q])}% ({stat([x['int8_acc'] - x['fp32_acc'] for x in q], signed=True)}) | "
          f"{stat([x['flip_rate'] for x in p])}% | {stat([x['flip_rate'] for x in q])}% | "
          f"{stat([x['expected_flip_from_home_confidence'] for x in q])}% |")

home_p = [r["tests"]["home"] for r in runs]
home_q = [r["tests_qat"]["home"] for r in runs]
for name in ("HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"):
    i = classes.index(name)
    print(f"{name}: FP32 {stat([x['per_class_recall_fp32'][i] for x in home_p])}, "
          f"PTQ {stat([x['per_class_recall_int8'][i] for x in home_p])}, QAT {stat([x['per_class_recall_int8'][i] for x in home_q])}")
print("size MB", stat([r["size_mb_fp32"] for r in runs], pct=False), stat([r["size_mb_int8"] for r in runs], pct=False))
print("cpu ms home", stat([r["tests_qat"]["home"]["cpu_ms_fp32"] for r in runs], pct=False),
      stat([r["tests_qat"]["home"]["cpu_ms_int8"] for r in runs], pct=False))
