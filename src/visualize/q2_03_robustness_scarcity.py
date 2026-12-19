import numpy as np
import matplotlib.pyplot as plt

from viz_common import CFG, PALETTE, load_result, save, setup

setup()
r = load_result("outputs/results/q2/q2_robustness_coefs.csv")
dist_labels = {"lognormal": "对数正态", "weibull": "Weibull"}
primary = CFG["q2"]["primary_dist"]
models = []
for d in CFG["q2"]["distributions"]:
    name = dist_labels.get(d, d)
    models.append((f"main_{d}", f"主模型（{name}）" if d == primary else f"{name} AFT"))
models += [
    ("drop_speeders", "剔除快答样本"),
    ("no_demographics", "不含人口学控制"),
    ("additive", "无交互项"),
]
r = r[r["model"].isin([m for m, _ in models]) & r["term"].isin(["s2", "s3"])].copy()
r["tr"] = np.exp(r["coef"])
r["lo"] = np.exp(r["ci_low"])
r["hi"] = np.exp(r["ci_high"])
series = [
    ("s2", 0.16, PALETTE[2], "s", "余票适中 vs 余票多"),
    ("s3", -0.16, PALETTE[9], "^", "余票紧张 vs 余票多"),
]

fig, ax = plt.subplots(figsize=(5.4, 3.1))
for i, (model, _) in enumerate(models):
    y = len(models) - 1 - i
    for term, offset, color, marker, lab in series:
        row = r[(r["model"] == model) & (r["term"] == term)].iloc[0]
        ax.errorbar(row["tr"], y + offset,
                    xerr=[[row["tr"] - row["lo"]], [row["hi"] - row["tr"]]],
                    fmt=marker, color=color, ecolor=color, capsize=2,
                    markersize=5, elinewidth=1.0, label=lab if i == 0 else None)

ax.axvline(1, color="#666666", linestyle="--", linewidth=0.8)
ax.set_yticks(range(len(models)))
ax.set_yticklabels([lab for _, lab in models][::-1], fontsize=8.5)
ax.set_ylim(-0.6, len(models) - 0.4)
ax.set_xlim(0.97, 1.30)
ax.set_xlabel("时间比（WTP 乘性效应，95% CI）")
ax.tick_params(axis="x", labelsize=8.5)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8.5)
save(fig, "q2_03_robustness_scarcity", (5.4, 3.1))
