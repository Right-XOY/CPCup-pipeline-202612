import numpy as np
import matplotlib.pyplot as plt

from viz_common import PALETTE, add_panel_labels, finalize_figure, load_result, save, setup

setup()

d = load_result("outputs/results/q0/q0_sample_profile.csv")
SEQ_BLUE = [PALETTE[i] for i in (5, 3, 2, 1, 0)]
PANELS = [("q4_price_compare", "比价习惯"), ("q5_pay_better", "座位溢价意愿")]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, (var, title) in zip(axes, PANELS):
    s = d[d["variable"] == var].sort_values("order")
    y = np.arange(len(s))
    ax.barh(y, s["pct"], height=0.62, color=SEQ_BLUE, edgecolor="none", zorder=3)
    for yi, pct in zip(y, s["pct"]):
        ax.text(pct + 0.5, yi, f"{pct:.1f}%", va="center", ha="left",
                fontsize=8.2, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(s["category"], fontsize=8.5)
    ax.set_ylim(len(s) - 0.5, -0.5)
    ax.set_xlim(0, 28)
    ax.set_xticks([0, 10, 20])
    ax.tick_params(axis="both", length=0, labelsize=8.2)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_title(title, fontsize=9.5, pad=6, color="#222222")

fig.supxlabel("占比（%）", fontsize=9)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes), style="nature")
save(fig, "q0_03_price_attitude", (7.2, 2.8))
