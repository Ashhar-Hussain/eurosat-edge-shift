"""Figure: accuracy lost to INT8 by region, and per-class recall before and after INT8 at home."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "ptq_run_clip4.json"
key = sys.argv[2] if len(sys.argv) > 2 else "tests"          # "tests" (PTQ) or "tests_qat"
res = json.loads(src.read_text())
CLASSES = res["summary"]["classes"]
REGIONS = [("home", "Home\n(West, held out)"), ("central", "Central\nEurope"), ("east", "Eastern\nEurope")]
VARIANTS = [("all13", "All 13 bands", "#257de0"), ("rgb", "Visible bands (RGB)", "#f47230")]
NICE = {"HerbaceousVegetation": "Herbaceous veg.", "PermanentCrop": "Permanent crop", "AnnualCrop": "Annual crop", "SeaLake": "Sea or lake"}

def runs(v):
    return [r for r in res["runs"] if r["variant"] == v]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})

ax = axes[0]
x = np.arange(len(REGIONS))
for i, (v, label, color) in enumerate(VARIANTS):
    d = np.array([[(r[key][reg]["int8_acc"] - r[key][reg]["fp32_acc"]) * 100 for r in runs(v)] for reg, _ in REGIONS])
    xx = x + (i - 0.5) * 0.22
    ax.vlines(xx, d.min(1), d.max(1), color=color, linewidth=2.2, zorder=2)
    ax.plot(xx, d.mean(1), "o", color=color, markersize=9, label=label, zorder=3, markeredgecolor="white", markeredgewidth=1.5)
    for xv, m in zip(xx, d.mean(1)):
        ax.text(xv + (0.07 if i else -0.07), m, f"{m:+.1f}", va="center", ha="left" if i else "right", fontsize=8.5, color="#333333")
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set_xticks(x, [lab for _, lab in REGIONS])
ax.set_ylabel("INT8 minus FP32 accuracy (points)")
ax.set_title("8-bit costs about 12 points even at home", loc="left", fontsize=11)
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
ax.set_ylim(min(-20, ax.get_ylim()[0]), 2)
ax.legend(frameon=False, loc="lower left")

ax = axes[1]
order = np.argsort([np.mean([r[key]["home"]["per_class_recall_int8"][c] for v, _, _ in VARIANTS for r in runs(v)]) for c in range(len(CLASSES))])
y = np.arange(len(CLASSES))
for i, (v, label, color) in enumerate(VARIANTS):
    a = np.mean([r[key]["home"]["per_class_recall_fp32"] for r in runs(v)], 0)[order] * 100
    b = np.mean([r[key]["home"]["per_class_recall_int8"] for r in runs(v)], 0)[order] * 100
    yy = y + (i - 0.5) * 0.32
    ax.hlines(yy, b, a, color=color, linewidth=2, alpha=0.6, zorder=2)
    ax.plot(a, yy, "o", markerfacecolor="white", markeredgecolor=color, markeredgewidth=2, markersize=7, zorder=3, label=f"{label}: FP32")
    ax.plot(b, yy, "o", color=color, markersize=7, zorder=3, markeredgecolor="white", markeredgewidth=1, label=f"{label}: INT8")
ax.set_yticks(y, [NICE.get(CLASSES[c], CLASSES[c]) for c in order])
ax.set_xlabel("Recall at home (%)")
ax.set_xlim(0, 103)
ax.set_title("The loss sits in a few smooth, low-contrast classes", loc="left", fontsize=11)
ax.xaxis.grid(True, color="#e6e6e6", zorder=0)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=1)
n = len({r["seed"] for r in res["runs"]})
what = "post-training static INT8 (x86, per-channel weights)" if key == "tests" else "quantization-aware training, then INT8"
fig.text(0.01, 0.01, f"EuroSAT (Sentinel-2), MobileNetV2 trained on Western Europe only, {what}. Dots are means over {n} seeds; bars span min to max.", fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = ROOT / "assets" / ("int8_loss.png" if key == "tests" else "int8_loss_qat.png")
fig.savefig(out, dpi=160)
print("saved", out)
