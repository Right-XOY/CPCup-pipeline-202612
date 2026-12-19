import numpy as np
import matplotlib.pyplot as plt

from viz_common import (PALETTE, add_panel_labels, finalize_figure, load_result, save, setup)

setup()
d = load_result("outputs/results/q2/q2_marginal_effects.csv")
d = d[d["type"] == "heterogeneity"]
panels = [
    ("price_sens", "价格敏感度", [1, 2, 3, 4, 5], ["1", "2", "3", "4", "5"], "价格敏感度得分"),
    ("c_pref", "C位偏好", [1, 2, 3, 4, 5], ["1", "2", "3", "4", "5"], "C位偏好得分"),
    ("freq", "观演频率", [0, 1, 2, 3, 4], ["0次", "1–2次", "3–5次", "6–10次", "11次+"], "年观演频率"),
]
series = [
    ("scarcity_s2_vs_s1", PALETTE[2], "s", "--", "余票适中 vs 余票多"),
    ("scarcity_s3_vs_s1", PALETTE[9], "^", "-", "余票紧张 vs 余票多"),
]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, (mod, title, ticks, ticklabels, xlabel) in zip(axes, panels):
    sub = d[d["modifier"] == mod]
    for term, color, marker, ls, lab in series:
        s = sub[sub["term"] == term].sort_values("modifier_value")
        x = s["modifier_value"].to_numpy()
        y = s["est_pp"].to_numpy()
        err = np.vstack([y - s["ci_low"].to_numpy(), s["ci_high"].to_numpy() - y])
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, linestyle=ls,
                    linewidth=1.2, markersize=4.5, capsize=2, elinewidth=0.9, label=lab)
    ax.axhline(0, color="#999999", linestyle=":", linewidth=0.7)
    ax.set_title(title, fontsize=9.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_xlim(ticks[0] - 0.3, ticks[-1] + 0.3)

axes[0].set_ylabel("对中位 MAPR 的边际效应（百分点）")
axes[0].set_ylim(-4, 30)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8.5)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes), style="nature")
save(fig, "q2_02_heterogeneity_effects", (7.2, 3.0))
