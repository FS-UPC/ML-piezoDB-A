"""Graphical abstract for Paper A (Elsevier: >= 1328 x 531 px, readable at 13 x 5 cm).

Run after modeling/ablation.py:  ../.venv/bin/python graphical_abstract_A.py
Writes graphical-abstract.pdf/.png into article-A/latex/graphical-abstract/ (override with PAPER_A_GA_DIR).
"""
import os
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("PAPER_A_GA_DIR", ROOT / "article-A/latex/graphical-abstract")); OUT.mkdir(parents=True, exist_ok=True)
A = pd.read_csv(ROOT / "modeling/results/ablation_summary.csv")
GRAY, INK, BLUE = "#8a8f98", "#1f2328", "#257de0"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})

fig = plt.figure(figsize=(13 / 2.54 * 1.6, 5 / 2.54 * 1.6))   # 13 x 5 cm aspect, scaled for legibility
ax = fig.add_axes([0, 0, 0.64, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")


def box(x, y, w, h, text, fc, bold=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=GRAY, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))


box(0.15, 1.3, 2.3, 2.4, "Auto-generated\ndatabases\n\n4 text-mined\n(rule-based),\n~227k records\n+ 1 LLM-generated", "#e8f1fc")
arrow(2.5, 2.5, 3.05, 2.5)
mods = ["M1  units, flags", "M2  composition resolver\n      + extractive local LLM", "M3  chemistry & transition filters",
        "M4  cross-database consistency", "M5  ML-aware evaluation", "M6  quality-aware augmentation"]
ax.add_patch(FancyBboxPatch((3.1, 0.25), 4.3, 4.5, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec=BLUE, lw=1.5))
ax.text(5.25, 4.45, "Open workflow", ha="center", va="center", fontsize=10, fontweight="bold", color=BLUE)
for i, m in enumerate(mods):
    ax.text(3.3, 3.85 - i * 0.62, m, ha="left", va="center", fontsize=8, color=INK)
arrow(7.45, 2.5, 8.0, 2.5)
box(8.05, 1.3, 1.85, 2.4, "ML-ready\ndata\n\nformula,\ntransition type,\nprovenance", "#e8f1fc")

# right: the boost, same held-out compositions
bx = fig.add_axes([0.71, 0.2, 0.27, 0.62])
lab = {"d33": "$\\log_{10} d_{33}$ (bulk)", "TC": "$T_C$"}
x = 0
for t in ["d33", "TC"]:
    a = A[A.target == t].set_index("stage")
    r0, r4 = a.loc["S0", "R2"], a.loc["S4", "R2"]
    bx.bar([x, x + 0.8], [r0, r4], width=0.7, color=[GRAY, BLUE])
    for xx, v in [(x, r0), (x + 0.8, r4)]:
        bx.text(xx, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    mae = 100 * (a.loc["S4", "MAE"] - a.loc["S0", "MAE"]) / a.loc["S0", "MAE"]
    bx.text(x + 0.8, 0.03, f"MAE\n{mae:+.0f}%".replace("-", "\u2212"), ha="center", va="bottom", fontsize=7,
            color="white", fontweight="bold", linespacing=1.1, transform=bx.transData, zorder=5)
    x += 2.2
bx.set_xticks([0.4, 2.6]); bx.set_xticklabels([lab["d33"], lab["TC"]])
bx.set_ylim(0, 0.75); bx.set_ylabel("$R^2$, held-out compositions", fontsize=8)
for s in ("top", "right"):
    bx.spines[s].set_visible(False)
bx.text(0.0, 1.13, "Same held-out compositions", transform=bx.transAxes, fontsize=9, fontweight="bold", color=INK)
bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
          labels=["as released", "with workflow"], fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.08), ncol=2)
fig.savefig(OUT / "graphical-abstract.pdf"); fig.savefig(OUT / "graphical-abstract.png", dpi=300)
print("wrote", OUT / "graphical-abstract.pdf")
