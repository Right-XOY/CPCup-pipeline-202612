import numpy as np
import matplotlib.pyplot as plt

from viz_common import BG_COLOR, PALETTE, load_result, save, setup

setup()
d = load_result("outputs/results/q1/q1_censoring_summary.csv").set_index("scarcity_level")
order = [3, 2, 1, 0]
labels = ["余票紧张", "余票适中", "余票多", "总体"]
counts = [int(d.loc[i, "n"]) for i in order]
segments = [
    ("左删失", "pct_left", PALETTE[2]),
    ("区间删失", "pct_interval", PALETTE[5]),
    ("右删失", "pct_right", PALETTE[9]),
]

fig, ax = plt.subplots(figsize=(5.5, 2.7))
left = np.zeros(len(order))
for name, col, color in segments:
    vals = d.loc[order, col].to_numpy(float)
    bars = ax.barh(range(len(order)), vals, left=left, height=0.58,
                   color=color, edgecolor=BG_COLOR, linewidth=0.6, label=name)
    for i, (b, v) in enumerate(zip(bars, vals)):
        if v >= 7:
            ax.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center",
                    fontsize=7.5, color="white" if color != PALETTE[5] else "#1A1A1A")
        else:
            ax.text(left[i] + v + 0.8, i, f"{v:.1f}%", ha="left", va="center",
                    fontsize=7.5, color="#333333")
    left += vals

ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{lab}（n={n}）" for lab, n in zip(labels, counts)], fontsize=8.5)
ax.set_xlim(0, 100)
ax.set_xlabel("占比（%）")
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.tick_params(axis="x", labelsize=8.5)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8.5)
save(fig, "q1_02_censoring_structure", (5.5, 2.7))
