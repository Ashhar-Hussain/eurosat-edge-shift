"""Figure: what 8-bit costs after post-training quantization (PTQ) and after quantization-aware training (QAT).

python scripts/plot_ptq_vs_qat.py results/<run>.json [assets/<name>.png]   ->  assets/ptq_vs_qat.png by default
Left: INT8 minus FP32 accuracy per region, both band sets, PTQ (hollow) and QAT (filled); dots are seed means,
bars span min to max. Right: recall per class at home for the 13-band model, FP32, PTQ and QAT.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1])
res = json.loads(src.read_text())
CLASSES = res["summary"]["classes"]
REGIONS = [("home", "Home\n(West, held out)"), ("central", "Central\nEurope"), ("east", "Eastern\nEurope")]
VARIANTS = [("all13", "13 bands", "#257de0"), ("rgb", "Visible bands", "#f47230")]
METHODS = [("tests", "after training (PTQ)"), ("tests_qat", "trained for it (QAT)")]
NICE = {"HerbaceousVegetation": "Herbaceous veg.", "PermanentCrop": "Permanent crop", "AnnualCrop": "Annual crop", "SeaLake": "Sea or lake"}
INK, SOFT = "#222222", "#666666"


def runs(v):
    return [r for r in res["runs"] if r["variant"] == v]


VARIANTS = [vv for vv in VARIANTS if runs(vv[0])]   # a run may hold one band set only


def delta(v, key, reg):
    return np.array([(r[key][reg]["int8_acc"] - r[key][reg]["fp32_acc"]) * 100 for r in runs(v)])


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1.05, 1.2]})

# Left panel: accuracy change by region.
ax = axes[0]
x = np.arange(len(REGIONS))
offsets = [-0.27, -0.09, 0.09, 0.27] if len(VARIANTS) == 2 else [-0.1, 0.1]
k = 0
for v, vlabel, color in VARIANTS:
    for key, mlabel in METHODS:
        d = np.array([delta(v, key, reg) for reg, _ in REGIONS])
        xx = x + offsets[k]
        ax.vlines(xx, d.min(1), d.max(1), color=color, linewidth=2, zorder=2, alpha=0.9)
        filled = key == "tests_qat"
        ax.plot(xx, d.mean(1), "o", markersize=8.5, zorder=3, color=color,
                markerfacecolor=color if filled else "white", markeredgewidth=2,
                label=f"{vlabel}, {mlabel}")
        k += 1
ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
ax.set_xticks(x, [lab for _, lab in REGIONS])
ax.set_ylabel("INT8 minus FP32 accuracy (points)")
ptq_home = delta("all13", "tests", "home").mean()
qat_home = delta("all13", "tests_qat", "home").mean()
ax.set_title(f"Training for 8 bits cuts the loss at home\nfrom {abs(ptq_home):.1f} to {abs(qat_home):.1f} points (13 bands)", loc="left", fontsize=11)
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
lo = min(-1.0, min(delta(v, key, reg).min() for v, _, _ in VARIANTS for key, _ in METHODS for reg, _ in REGIONS))
ax.set_ylim(lo * 1.12 - 0.5, 1.5)
ax.legend(frameon=False, loc="lower left", fontsize=8.5)

# Right panel: recall per class at home, 13 bands.
ax = axes[1]
def recall(key, field):
    vals = np.array([[np.nan if v is None else v for v in r[key]["home"][field]] for r in runs("all13")], float)
    return np.nanmean(vals, 0) * 100


rec = {"fp32": recall("tests", "per_class_recall_fp32"), "ptq": recall("tests", "per_class_recall_int8"),
       "qat": recall("tests_qat", "per_class_recall_int8")}
order = np.argsort(rec["ptq"])
y = np.arange(len(CLASSES))
lows = np.minimum.reduce([rec["fp32"], rec["ptq"], rec["qat"]])[order]
highs = np.maximum.reduce([rec["fp32"], rec["ptq"], rec["qat"]])[order]
ax.hlines(y, lows, highs, color="#c9d9ef", linewidth=3, zorder=1)
ax.plot(rec["fp32"][order], y, "o", color="#333333", markerfacecolor="white", markeredgewidth=1.6, markersize=7, zorder=3, label="FP32 (no compression)")
ax.plot(rec["ptq"][order], y, "o", color="#257de0", markerfacecolor="white", markeredgewidth=2, markersize=7.5, zorder=3, label="INT8 after training (PTQ)")
ax.plot(rec["qat"][order], y, "o", color="#257de0", markersize=7.5, zorder=4, markeredgecolor="white", markeredgewidth=1, label="INT8 trained for it (QAT)")
ax.set_yticks(y, [NICE.get(CLASSES[c], CLASSES[c]) for c in order])
ax.set_xlabel("Recall at home, 13 bands (%)")
ax.set_xlim(min(0, lows.min() - 5), 103)
worst = order[0]
ax.set_title(f"{NICE.get(CLASSES[worst], CLASSES[worst])}: {rec['fp32'][worst]:.0f}% before, {rec['ptq'][worst]:.0f}% after PTQ,\n{rec['qat'][worst]:.0f}% after QAT", loc="left", fontsize=11)
ax.xaxis.grid(True, color="#e6e6e6", zorder=0)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)

n = len({r["seed"] for r in res["runs"]})
seeds = f"{n} seeds per setting; dots are means, bars span min to max." if n > 1 else "One seed (a check, not the full study)."
fig.text(0.01, 0.012, f"EuroSAT (Sentinel-2), MobileNetV2 trained on Western Europe only; INT8 = x86 static quantization. "
         f"{seeds} {res.get('device', '')}, PyTorch {res.get('torch', '')}.", fontsize=8.3, color=SOFT)
fig.tight_layout(rect=(0, 0.045, 1, 1))
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "assets" / "ptq_vs_qat.png"
fig.savefig(out, dpi=160)
print("saved", out)
