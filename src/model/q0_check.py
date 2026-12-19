import numpy as np
import pandas as pd
from scipy import stats

from config import CFG, rpath
from data import SCARCITY_LABELS, load_data, get_center, build_design

MANIP_VARS = [
    ("q7_scarcity_recoded", "Q7 稀缺感知（反向计分）"),
    ("q8_sellout", "Q8 预期售空"),
]
ORDINAL_BALANCE = [
    ("q4_price_compare", "Q4 比价习惯"),
    ("q5_pay_better", "Q5 愿为更好座位多付"),
    ("frequency_ord", "观演频率"),
]
CATEGORICAL_BALANCE = [
    ("gender", "性别"),
    ("age", "年龄"),
    ("city", "城市"),
]
CORR_VARS = ["scarcity_level", "q4_price_compare", "q5_pay_better",
             "frequency_ord", "q7_scarcity_recoded", "q8_sellout"]


def eta_squared(groups):
    allv = np.concatenate(groups)
    grand = allv.mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    return float(ssb / ((allv - grand) ** 2).sum())


def cohen_d(a, b):
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled)


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def vif_table(X):
    mat = X.drop(columns=["const"]).to_numpy(float)
    return pd.Series(np.diag(np.linalg.inv(np.corrcoef(mat, rowvar=False))),
                     index=X.columns.drop("const"))


def main():
    cfg = CFG["q0"]
    out = rpath(CFG["paths"]["q0_results"])
    out.mkdir(parents=True, exist_ok=True)
    df = load_data()
    levels = sorted(SCARCITY_LABELS)

    manip_rows, pair_rows = [], []
    for col, label in MANIP_VARS:
        groups = [df.loc[df["scarcity_level"] == lv, col].dropna().to_numpy(float) for lv in levels]
        f, p_f = stats.f_oneway(*groups)
        h, p_h = stats.kruskal(*groups)
        rho, p_rho = stats.spearmanr(df["scarcity_level"], df[col])
        rec = {"variable": col, "label": label}
        for lv, g in zip(levels, groups):
            rec[f"n_s{lv}"] = len(g)
            rec[f"mean_s{lv}"] = round(float(g.mean()), 3)
            rec[f"sd_s{lv}"] = round(float(g.std(ddof=1)), 3)
            rec[f"median_s{lv}"] = round(float(np.median(g)), 1)
        rec.update({
            "anova_f": round(float(f), 2),
            "anova_p": float(p_f),
            "eta2": round(eta_squared(groups), 3),
            "kw_h": round(float(h), 2),
            "kw_p": float(p_h),
            "spearman_rho": round(float(rho), 3),
            "spearman_p": float(p_rho),
        })
        manip_rows.append(rec)

        tests = []
        for a, b in cfg["comparisons"]:
            ga, gb = groups[levels.index(a)], groups[levels.index(b)]
            u, p_u = stats.mannwhitneyu(ga, gb, alternative="two-sided")
            tests.append((a, b, ga, gb, u, p_u))
        adj = holm([t[5] for t in tests])
        for (a, b, ga, gb, u, p_u), p_adj in zip(tests, adj):
            pair_rows.append({
                "variable": col,
                "label": label,
                "comparison": f"{SCARCITY_LABELS[a]} vs {SCARCITY_LABELS[b]}",
                "mean_high": round(float(ga.mean()), 3),
                "mean_low": round(float(gb.mean()), 3),
                "mean_diff": round(float(ga.mean() - gb.mean()), 3),
                "cohen_d": round(cohen_d(ga, gb), 3),
                "cliff_delta": round(float(2 * u / (len(ga) * len(gb)) - 1), 3),
                "mwu_u": float(u),
                "p_raw": float(p_u),
                "p_holm": float(p_adj),
            })

    pd.DataFrame(manip_rows).to_csv(
        out / "q0_manipulation_check.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_rows).to_csv(
        out / "q0_manipulation_pairwise.csv", index=False, encoding="utf-8-sig")

    cat_rows = []
    for col, label in CATEGORICAL_BALANCE:
        table = pd.crosstab(df[col], df["scarcity_level"])
        chi2, p, dof, expected = stats.chi2_contingency(table)
        n = table.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        cat_rows.append({
            "variable": col,
            "label": label,
            "n": int(n),
            "chi2": round(float(chi2), 2),
            "dof": int(dof),
            "p_value": round(float(p), 4),
            "cramers_v": round(float(v), 3),
            "min_expected": round(float(expected.min()), 1),
        })
    pd.DataFrame(cat_rows).to_csv(
        out / "q0_balance_categorical.csv", index=False, encoding="utf-8-sig")

    ord_rows = []
    for col, label in ORDINAL_BALANCE:
        groups = [df.loc[df["scarcity_level"] == lv, col].dropna().to_numpy(float) for lv in levels]
        f, p_f = stats.f_oneway(*groups)
        h, p_h = stats.kruskal(*groups)
        diffs = [abs(cohen_d(groups[i], groups[j]))
                 for i in range(len(levels)) for j in range(i + 1, len(levels))]
        row = {"variable": col, "label": label}
        for lv, g in zip(levels, groups):
            row[f"n_s{lv}"] = len(g)
            row[f"mean_s{lv}"] = round(float(g.mean()), 3)
            row[f"sd_s{lv}"] = round(float(g.std(ddof=1)), 3)
        row.update({
            "anova_f": round(float(f), 2),
            "anova_p": round(float(p_f), 4),
            "eta2": round(eta_squared(groups), 3),
            "kw_h": round(float(h), 2),
            "kw_p": round(float(p_h), 4),
            "max_abs_d": round(float(max(diffs)), 3),
        })
        ord_rows.append(row)
    pd.DataFrame(ord_rows).to_csv(
        out / "q0_balance_ordinal.csv", index=False, encoding="utf-8-sig")

    corr = df[CORR_VARS].corr(method="spearman").round(3).reset_index()
    corr = corr.rename(columns={corr.columns[0]: "variable"})
    corr.to_csv(out / "q0_correlation.csv", index=False, encoding="utf-8-sig")

    center = get_center(df)
    vif_rows = []
    for spec in cfg["vif_specs"]:
        v = vif_table(build_design(df, center, spec))
        for term, val in v.items():
            vif_rows.append({"spec": spec, "term": term, "vif": round(float(val), 2)})
    pd.DataFrame(vif_rows).to_csv(
        out / "q0_vif.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
