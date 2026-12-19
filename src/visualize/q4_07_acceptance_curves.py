import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from viz_common import (CFG, SCARCITY_COLORS, SCARCITY_LINESTYLES,
                        add_panel_labels, finalize_figure, load_result, save, setup)

setup()
d = load_result("outputs/results/q4/q4_acceptance_curves.csv")
quantiles = ["P25", "P50", "P75"]
labels = {1: "余票多", 2: "余票适中", 3: "余票紧张"}
edge = (CFG["q4"]["observed_max_price"] / CFG["schema"]["reference_price"] - 1) * 100

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, q in zip(axes, quantiles):
    sub = d[d["price_sens_quantile"] == q]
    for s in (1, 2, 3):
        g = sub[sub["scarcity_level"] == s].sort_values("price")
        x = g["premium_pct"].to_numpy()
        c = SCARCITY_COLORS[s]
        ax.fill_between(x, g["accept_ci_low"], g["accept_ci_high"], color=c, alpha=0.12, linewidth=0)
        ax.plot(x, g["accept_prob"], color=c, linestyle=SCARCITY_LINESTYLES[s],
                linewidth=1.2, label=labels[s])
    ax.axvline(edge, color="#666666", linestyle="--", linewidth=0.8)
    ax.axvspan(edge, 78, color="#BDBDBD", alpha=0.16, linewidth=0)
    ax.set_title(f"价格敏感 {q}", fontsize=9.5)
    ax.set_xlim(-1.5, 77)
    ax.set_ylim(0, 0.85)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("溢价率（%）", fontsize=9)
    ax.tick_params(labelsize=8.5)

axes[0].set_ylabel("C位接受概率", fontsize=9)
axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8])
handles, labs = axes[0].get_legend_handles_labels()
handles.append(Patch(facecolor="#BDBDBD", alpha=0.35, label="外推区（>920元）"))
fig.legend(handles, labs + ["外推区（>920元）"], loc="outside lower center", ncol=4, fontsize=8.5)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes), style="nature")
save(fig, "q4_07_acceptance_curves", (7.2, 2.9))
