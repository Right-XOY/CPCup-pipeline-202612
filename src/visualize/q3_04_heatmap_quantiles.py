import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from viz_common import BG_COLOR, add_panel_labels, finalize_figure, load_result, save, setup

setup()
d = load_result("outputs/results/q3/q3_threshold_grid.csv")
quantiles = ["P25", "P50", "P75"]
panels = [d[d["quantile"] == q].pivot(
    index="price_sens", columns="scarcity_level", values="mapr_est").reindex(
    index=[1, 2, 3, 4, 5], columns=[1, 2, 3]) for q in quantiles]
vmax = float(np.ceil(np.abs(np.concatenate([p.to_numpy(float).ravel() for p in panels])).max() / 10) * 10)
norm = Normalize(vmin=-vmax, vmax=vmax)
cmap = plt.get_cmap("RdBu_r")

fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.0))
for ax, q, mat in zip(axes, quantiles, panels):
    vals = mat.to_numpy(float)
    sns.heatmap(vals, ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax, center=0,
                annot=False, cbar=False, square=True, linewidths=0.6, linecolor=BG_COLOR,
                xticklabels=["余票多", "余票适中", "余票紧张"],
                yticklabels=["1", "2", "3", "4", "5"])
    for i, j in (np.unravel_index(np.argmax(vals), vals.shape),
                 np.unravel_index(np.argmin(vals), vals.shape)):
        ax.text(j + 0.5, i + 0.5, f"{vals[i, j]:.1f}", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="black")
    ax.set_title(q, fontsize=9.5)
    ax.set_xlabel("余票压力", fontsize=9)
    ax.tick_params(labelsize=8.5, length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

axes[0].set_ylabel("价格敏感度", fontsize=9)
sm = ScalarMappable(norm=norm, cmap=cmap)
cbar = fig.colorbar(sm, ax=list(axes), location="bottom", orientation="horizontal",
                    shrink=0.55, pad=0.04, aspect=32)
cbar.set_ticks(np.arange(-vmax, vmax + 1, 20))
cbar.set_label("MAPR（%）", fontsize=9)
cbar.ax.tick_params(labelsize=8)
finalize_figure(fig)
add_panel_labels(fig, axes=list(axes), style="nature")
save(fig, "q3_04_heatmap_quantiles", (7.2, 4.0))
