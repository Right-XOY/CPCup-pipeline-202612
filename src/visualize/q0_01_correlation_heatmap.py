import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from viz_common import BG_COLOR, load_result, save, setup

setup()

LABELS = {
    "scarcity_level": "余票压力",
    "q4_price_compare": "比价习惯",
    "q5_pay_better": "C位偏好",
    "frequency_ord": "观演频率",
    "q7_scarcity_recoded": "感知稀缺",
    "q8_sellout": "预期售空",
}
corr = load_result("outputs/results/q0/q0_correlation.csv").set_index("variable")
ticks = [LABELS[c] for c in corr.columns]
vals = corr.to_numpy(float)
annot = np.where(np.abs(vals) < 0.005, "0.00", np.char.mod("%.2f", vals))

fig, ax = plt.subplots(figsize=(4.6, 4.0))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
            annot=annot, fmt="", annot_kws={"fontsize": 8},
            cbar_kws={"label": "Spearman ρ", "shrink": 0.72},
            linewidths=0.6, linecolor=BG_COLOR, square=True,
            xticklabels=ticks, yticklabels=ticks, ax=ax)
ax.tick_params(labelsize=8.5, length=0)
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
ax.set_xlabel("")
ax.set_ylabel("")
save(fig, "q0_01_correlation_heatmap", (4.6, 4.0))
