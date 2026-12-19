import numpy as np
import matplotlib.pyplot as plt

from viz_common import BG_COLOR, CFG, PALETTE, load_result, save, setup

setup()
d = load_result("outputs/results/q2/q2_coefficients.csv")
d = d[d["distribution"] == CFG["q2"]["primary_dist"]].set_index("term")
terms = ["s2", "s3", "price_sens", "c_pref", "freq", "q7_scarcity", "q8_sellout",
         "s2_x_price", "s3_x_price", "s2_x_cpref", "s3_x_cpref", "s2_x_freq", "s3_x_freq"]
labels = {
    "s2": "余票适中 vs 余票多", "s3": "余票紧张 vs 余票多",
    "price_sens": "价格敏感度", "c_pref": "C位偏好", "freq": "观演频率",
    "q7_scarcity": "感知稀缺（Q7）", "q8_sellout": "预期售空（Q8）",
    "s2_x_price": "余票适中 × 价格敏感度", "s3_x_price": "余票紧张 × 价格敏感度",
    "s2_x_cpref": "余票适中 × C位偏好", "s3_x_cpref": "余票紧张 × C位偏好",
    "s2_x_freq": "余票适中 × 观演频率", "s3_x_freq": "余票紧张 × 观演频率",
}
d = d.loc[terms].iloc[::-1]
y = np.arange(len(d))

fig, ax = plt.subplots(figsize=(5.6, 4.9))
for yi, (_, row) in zip(y, d.iterrows()):
    lo, hi = np.exp(row["ci_low"]), np.exp(row["ci_high"])
    ax.plot([lo, hi], [yi, yi], color=PALETTE[0], linewidth=1.2)
    ax.plot(row["time_ratio"], yi, "o", color=PALETTE[0], markersize=5,
            markeredgecolor=BG_COLOR, markeredgewidth=0.4)
    p = row["p_value"]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    ax.text(1.30, yi, stars, ha="center", va="center", fontsize=8.5, color="#333333")

ax.axvline(1, color="#666666", linestyle="--", linewidth=0.8)
ax.axhline(5.5, color="#D0D0D0", linewidth=0.6)
ax.set_yticks(y)
ax.set_yticklabels([labels[t] for t in d.index], fontsize=8.5)
ax.set_xlim(0.82, 1.33)
ax.set_xticks([0.85, 0.95, 1.05, 1.15, 1.25])
ax.tick_params(axis="x", labelsize=8.5)
ax.set_xlabel("时间比（WTP 乘性效应，95% CI）")
save(fig, "q2_01_forest_aft", (5.6, 4.9))
