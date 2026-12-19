import numpy as np
import matplotlib.pyplot as plt

from viz_common import (SCARCITY_COLORS, SCARCITY_LINESTYLES, SCARCITY_MARKERS,
                        load_result, save, setup)

setup()
curves = load_result("outputs/results/q1/q1_turnbull_curves.csv")
summary = load_result("outputs/results/q1/q1_censoring_summary.csv")

fig, ax = plt.subplots(figsize=(5.2, 3.5))
for lvl in (1, 2, 3):
    d = curves[curves["scarcity_level"] == lvl].sort_values("mapr_pct")
    x = d["mapr_pct"].to_numpy()
    y = d["survival"].to_numpy()
    # 补首点以呈现左端阶梯下降
    x = np.r_[x[0], x]
    y = np.r_[1.0, y]
    rate = summary.loc[summary["scarcity_level"] == lvl, "pct_right"].iloc[0]
    ax.step(x, y, where="post", color=SCARCITY_COLORS[lvl],
            linestyle=SCARCITY_LINESTYLES[lvl], linewidth=1.3,
            label=f"{d['scarcity_label'].iloc[0]}（右删失 {rate:.1f}%）")
    ax.plot(d["mapr_pct"], d["survival"], linestyle="none",
            marker=SCARCITY_MARKERS[lvl], color=SCARCITY_COLORS[lvl], markersize=4)

ax.axvline(0, color="#9AA0A6", linestyle=":", linewidth=0.8)
ax.set_xlim(-49, 40)
ax.set_ylim(0, 1.03)
ax.set_xlabel("最高可接受溢价率 MAPR（%）")
ax.set_ylabel("生存概率 S(t)")
ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
ax.legend(loc="lower left", fontsize=8)
save(fig, "q1_01_turnbull_curves", (5.2, 3.5))
