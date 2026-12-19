import numpy as np
import matplotlib.pyplot as plt

from viz_common import BG_COLOR, PALETTE, load_result, save, setup

setup()
d = load_result("outputs/results/q3/q3_right_censoring.csv")
x = np.arange(len(d))
obs = d["observed_right_censor_rate"].to_numpy() * 100
mod = d["model_avg_right_censor_prob"].to_numpy() * 100
width = 0.34

fig, ax = plt.subplots(figsize=(5.0, 3.2))
b1 = ax.bar(x - width / 2, obs, width, color=PALETTE[0], edgecolor=BG_COLOR, label="观测右删失率")
b2 = ax.bar(x + width / 2, mod, width, color=PALETTE[3], edgecolor=BG_COLOR, label="模型预测右删失率")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(d["scarcity_label"], fontsize=9)
ax.set_xlabel("余票压力")
ax.set_ylabel("右删失率（%）")
ax.set_ylim(0, 34)
ax.tick_params(axis="y", labelsize=8.5)
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "q3_05_right_censoring", (5.0, 3.2))
