import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from viz_common import CFG, add_panel_labels, finalize_figure, load_result, save, setup

setup()
d = load_result("outputs/results/q4/q4_revenue_scenarios.csv")
lams = sorted(d["demand_supply_ratio"].unique())
colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(lams)))
quantiles = ["P25", "P50", "P75"]
labels = {1: "余票多", 2: "余票适中", 3: "余票紧张"}
edge = (CFG["q4"]["observed_max_price"] / CFG["schema"]["reference_price"] - 1) * 100

fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.4), sharex=True, sharey=True)
for r, q in enumerate(quantiles):
    for c, s in enumerate((1, 2, 3)):
        ax = axes[r, c]
        sub = d[(d["price_sens_quantile"] == q) & (d["scarcity_level"] == s)]
        for lam, col in zip(lams, colors):
            g = sub[sub["demand_supply_ratio"] == lam].sort_values("price")
            ax.plot(g["premium_pct"], g["expected_revenue"], color=col, linewidth=1.1,
                    label=f"λ={lam:.1f}")
        ax.axvline(edge, color="#666666", linestyle="--", linewidth=0.8)
        ax.axvspan(edge, 78, color="#BDBDBD", alpha=0.16, linewidth=0)
        ax.set_title(f"{labels[s]}（{q}）", fontsize=9)
        ax.set_xlim(-1.5, 77)
        ax.set_xticks([0, 20, 40, 60])
        ax.tick_params(labelsize=8)
        if r == 2:
            ax.set_xlabel("溢价率（%）", fontsize=9)

axes[0, 0].set_ylabel("每席期望收入（元）", fontsize=9)
handles, labs = axes[0, 0].get_legend_handles_labels()
handles.append(Patch(facecolor="#BDBDBD", alpha=0.35, label="外推区（>920元）"))
fig.legend(handles, labs + ["外推区（>920元）"], loc="outside lower center", ncol=6, fontsize=8)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes.ravel()), style="nature")
save(fig, "q4_09_revenue_curves", (7.2, 6.4))
