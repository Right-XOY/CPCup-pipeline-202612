import numpy as np
import pandas as pd

from config import CFG, rpath
from data import (SCARCITY_LABELS, quantile_label, load_data, build_intervals,
                  get_center, build_design, profile_frame)
from aft import (fit_aft, quantile_wtp, quantile_wtp_draws, survival_wtp,
                 survival_wtp_draws, sample_params)


def main():
    cfg2 = CFG["q2"]
    cfg = CFG["q3"]
    out = rpath(CFG["paths"]["q3_results"])
    out.mkdir(parents=True, exist_ok=True)
    alpha = cfg["alpha"]
    a2 = alpha / 2
    ref = CFG["schema"]["reference_price"]
    df = load_data()
    center = get_center(df)
    low, high, censor = build_intervals(df)
    X = build_design(df, center, "main")
    fit = fit_aft(X, low, high, cfg2["primary_dist"])
    draws = sample_params(fit, cfg["n_draws"], cfg["seed"])

    threshold = cfg["right_censor_wtp"]
    ps_levels = cfg["price_sens_levels"]
    rows = [{"scarcity_level": s, "q4_price_compare": p}
            for s in SCARCITY_LABELS for p in ps_levels]
    prof = profile_frame(center, rows)
    Xp = build_design(prof, center, "main")

    sc_rate = df.assign(_r=(df["censoring"] == "right").astype(float)).groupby("scarcity_level")["_r"].mean()
    cell = df.assign(_r=(df["censoring"] == "right").astype(float)).groupby(
        ["scarcity_level", "q4_price_compare"])["_r"].agg(["size", "mean"])

    pred_right = survival_wtp(fit, Xp, threshold)
    dr_right = survival_wtp_draws(draws, Xp, threshold, fit.kind)
    right_lo = np.quantile(dr_right, a2, axis=1)
    right_hi = np.quantile(dr_right, 1 - a2, axis=1)

    grid_rows = []
    for q in cfg["quantiles"]:
        lab = quantile_label(q)
        est = quantile_wtp(fit, Xp, q)
        dr = quantile_wtp_draws(draws, Xp, q, fit.kind)
        lo = np.quantile(dr, a2, axis=1)
        hi = np.quantile(dr, 1 - a2, axis=1)
        for i in range(len(prof)):
            s = int(prof.loc[i, "scarcity_level"])
            p = int(prof.loc[i, "q4_price_compare"])
            cell_rate = float(cell.loc[(s, p), "mean"]) if (s, p) in cell.index else np.nan
            cell_n = int(cell.loc[(s, p), "size"]) if (s, p) in cell.index else 0
            grid_rows.append({
                "scarcity_level": s,
                "scarcity_label": SCARCITY_LABELS[s],
                "price_sens": p,
                "quantile": lab,
                "mapr_est": round((est[i] / ref - 1) * 100, 3),
                "mapr_ci_low": round((lo[i] / ref - 1) * 100, 3),
                "mapr_ci_high": round((hi[i] / ref - 1) * 100, 3),
                "wtp_est": round(est[i], 2),
                "wtp_ci_low": round(lo[i], 2),
                "wtp_ci_high": round(hi[i], 2),
                "model_right_censor_prob": round(float(pred_right[i]), 4),
                "model_right_censor_prob_low": round(float(right_lo[i]), 4),
                "model_right_censor_prob_high": round(float(right_hi[i]), 4),
                "observed_right_censor_rate_scenario": round(float(sc_rate.loc[s]), 4),
                "observed_right_censor_rate_cell": round(cell_rate, 4),
                "cell_n": cell_n,
            })
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "q3_threshold_grid.csv", index=False, encoding="utf-8-sig")

    qvals = {q: int(round(float(np.quantile(df["q4_price_compare"], q))))
             for q in cfg["price_sens_quantiles"]}
    if len(set(qvals.values())) < len(qvals):
        raise ValueError(f"price_sens_quantiles 取整后出现重复档位: {qvals}")
    pd.DataFrame([{"quantile": quantile_label(q), "prob": q, "price_sens": v}
                  for q, v in qvals.items()]).to_csv(
        out / "q3_price_sensitivity_quantiles.csv", index=False, encoding="utf-8-sig")

    table = []
    for q, val in qvals.items():
        sub = grid[grid["price_sens"] == val].copy()
        sub.insert(3, "price_sens_quantile", quantile_label(q))
        table.append(sub)
    table = pd.concat(table, ignore_index=True)
    cols = ["scarcity_level", "scarcity_label", "price_sens", "price_sens_quantile",
            "quantile", "mapr_est", "mapr_ci_low", "mapr_ci_high",
            "wtp_est", "wtp_ci_low", "wtp_ci_high",
            "model_right_censor_prob", "model_right_censor_prob_low",
            "model_right_censor_prob_high", "observed_right_censor_rate_scenario",
            "observed_right_censor_rate_cell", "cell_n"]
    table[cols].to_csv(out / "q3_threshold_table.csv", index=False, encoding="utf-8-sig")

    for q in cfg["quantiles"]:
        lab = quantile_label(q)
        sub = grid[grid["quantile"] == lab]
        wide = sub.pivot(index=["scarcity_level", "scarcity_label"],
                         columns="price_sens", values="mapr_est").reset_index()
        wide.columns = ["scarcity_level", "scarcity_label"] + [f"ps{int(c)}" for c in wide.columns[2:]]
        wide.to_csv(out / f"q3_surface_{lab.lower()}.csv", index=False, encoding="utf-8-sig")

    df_pred = df.assign(_pred_right=survival_wtp(fit, X, threshold),
                        _is_right=(censor == "right").astype(float))
    rc = df_pred.groupby("scarcity_level").agg(
        n=("_is_right", "size"), n_right=("_is_right", "sum"),
        observed_right_censor_rate=("_is_right", "mean"),
        model_avg_right_censor_prob=("_pred_right", "mean")).reset_index()
    rc.insert(1, "scarcity_label", rc["scarcity_level"].map(SCARCITY_LABELS))
    for c in ["observed_right_censor_rate", "model_avg_right_censor_prob"]:
        rc[c] = rc[c].round(4)
    rc.to_csv(out / "q3_right_censoring.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
