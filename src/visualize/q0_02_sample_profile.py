import numpy as np
import matplotlib.pyplot as plt

from viz_common import BG_COLOR, PALETTE, add_panel_labels, finalize_figure, load_result, save, setup

setup()

d = load_result("outputs/results/q0/q0_sample_profile.csv")


def donut(ax, var, title, colors):
    s = d[d["variable"] == var].sort_values("order")
    pax = ax.inset_axes([0, 0, 1, 1])
    wedges, _ = pax.pie(s["pct"], colors=colors, startangle=90, counterclock=False,
                        wedgeprops=dict(width=0.36, edgecolor=BG_COLOR, linewidth=1.2))
    for w, cat, pct in zip(wedges, s["category"], s["pct"]):
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        x, y = 1.2 * np.cos(ang), 1.2 * np.sin(ang)
        pax.text(x, y, f"{cat} {pct:.1f}%", ha="left" if x >= 0 else "right",
                 va="center", fontsize=8.4, color="#222222")
    pax.text(0, 0, "N = 1500", ha="center", va="center", fontsize=8.5, color="#555555")
    pax.set_aspect("equal", adjustable="box")
    pax.axis("off")
    ax.axis("off")
    ax.set_title(title, fontsize=9.5, pad=6, color="#222222")


def bars(ax, var, title, slots):
    s = d[d["variable"] == var].sort_values("order")
    y = np.arange(len(s)) + (slots - len(s)) / 2
    ax.barh(y, s["pct"], height=0.62, color=PALETTE[0], edgecolor="none", zorder=3)
    for yi, pct in zip(y, s["pct"]):
        ax.text(pct + 0.8, yi, f"{pct:.1f}%", va="center", ha="left",
                fontsize=8.2, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(s["category"], fontsize=8.5)
    ax.set_ylim(slots - 0.5, -0.5)
    ax.set_xlim(0, 50)
    ax.set_xticks([0, 20, 40])
    ax.tick_params(axis="both", length=0, labelsize=8.2)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_title(title, fontsize=9.5, pad=6, color="#222222")


fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
donut(axes[0, 0], "gender", "性别", [PALETTE[1], PALETTE[3]])
donut(axes[0, 1], "city", "城市", [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]])
bars(axes[1, 0], "age", "年龄", 6)
bars(axes[1, 1], "frequency", "年观演频率", 5)
fig.supxlabel("占比（%）", fontsize=9)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes.flat), style="nature")
save(fig, "q0_02_sample_profile", (7.2, 4.8))
