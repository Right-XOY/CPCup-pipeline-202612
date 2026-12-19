import numpy as np
import pandas as pd

from config import CFG, rpath
from data import (SCARCITY_LABELS, quantile_label, load_data, build_intervals,
                  get_center, build_design, profile_frame)
from aft import fit_aft, survival_wtp, survival_wtp_draws, sample_params


def main():
    cfg2 = CFG["q2"]
    cfg = CFG["q4"]
    out = rpath(CFG["paths"]["q4_results"])
    out.mkdir(parents=True, exist_ok=True)
    alpha = cfg["alpha"]
    a2 = alpha / 2
    ref = CFG["schema"]["reference_price"]
    df = load_data()
    center = get_center(df)
    low, high, _ = build_intervals(df)
    X = build_design(df, center, "main")
    prices = np.arange(cfg["price_start"], cfg["price_stop"] + 1, cfg["price_step"], dtype=float)
    cap_idx = int(np.argmin(np.abs(prices - cfg["observed_max_price"])))

    qvals = {q: int(round(float(np.quantile(df["q4_price_compare"], q))))
             for q in cfg["price_sens_quantiles"]}
    if len(set(qvals.values())) < len(qvals):
        raise ValueError(f"price_sens_quantiles 取整后出现重复档位: {qvals}")
    rows = [{"scarcity_level": s, "q4_price_compare": v, "price_sens_quantile": quantile_label(q)}
            for q, v in qvals.items() for s in SCARCITY_LABELS]
    prof = profile_frame(center, rows)
    prof["scarcity_label"] = prof["scarcity_level"].map(SCARCITY_LABELS)
    Xp = build_design(prof, center, "main")

    fits = {d: fit_aft(X, low, high, d) for d in cfg2["distributions"]}
    primary = fits[cfg2["primary_dist"]]
    draws = sample_params(primary, cfg["n_draws"], cfg["seed"])

    obs_rate = (df["censoring"] == "right").groupby(df["scarcity_level"]).mean()

    def meta(i):
        return {"scarcity_level": int(prof.loc[i, "scarcity_level"]),
                "scarcity_label": prof.loc[i, "scarcity_label"],
                "price_sens": int(prof.loc[i, "q4_price_compare"]),
                "price_sens_quantile": prof.loc[i, "price_sens_quantile"]}

    S = np.stack([survival_wtp(primary, Xp, t) for t in prices])
    Sd = np.stack([survival_wtp_draws(draws, Xp, t, primary.kind) for t in prices])

    curve_rows = []
    for i in range(len(prof)):
        for k, t in enumerate(prices):
            lo, hi = np.quantile(Sd[k, i], [a2, 1 - a2])
            curve_rows.append({**meta(i), "price": t, "premium_pct": round((t / ref - 1) * 100, 2),
                               "accept_prob": round(float(S[k, i]), 4),
                               "accept_ci_low": round(float(lo), 4),
                               "accept_ci_high": round(float(hi), 4),
                               "is_extrapolated": bool(t > cfg["observed_max_price"])})
    pd.DataFrame(curve_rows).to_csv(out / "q4_acceptance_curves.csv", index=False, encoding="utf-8-sig")

    lams = cfg["demand_supply_levels"]
    rev_rows = []
    for lam in lams:
        # 每席期望收入 = 票价 × min(1, 需求库存比 × 接受概率)
        fill = np.minimum(1.0, lam * S)
        rev = prices[:, None] * fill
        for i in range(len(prof)):
            for k, t in enumerate(prices):
                rev_rows.append({**meta(i), "demand_supply_ratio": lam, "price": t,
                                 "premium_pct": round((t / ref - 1) * 100, 2),
                                 "accept_prob": round(float(S[k, i]), 4),
                                 "fill_rate": round(float(fill[k, i]), 4),
                                 "expected_revenue": round(float(rev[k, i]), 2)})
    pd.DataFrame(rev_rows).to_csv(out / "q4_revenue_scenarios.csv", index=False, encoding="utf-8-sig")

    def optimal_rows(Smat, dist, with_ci=False, Sdmat=None):
        recs = []
        for lam in lams:
            fill = np.minimum(1.0, lam * Smat)
            rev = prices[:, None] * fill
            kbest = rev.argmax(axis=0)
            base = prices[0] * fill[0]
            if with_ci:
                revd = prices[:, None, None] * np.minimum(1.0, lam * Sdmat)
                kd = revd.argmax(axis=0)
                rev_best_d = revd.max(axis=0)
            for i in range(len(prof)):
                k = int(kbest[i])
                rec = {"distribution": dist, **meta(i), "demand_supply_ratio": lam,
                       "optimal_price": float(prices[k]),
                       "optimal_premium_pct": round((prices[k] / ref - 1) * 100, 2),
                       "expected_revenue": round(float(rev[k, i]), 2),
                       "base_revenue": round(float(base[i]), 2),
                       "revenue_uplift_pct": round((rev[k, i] / base[i] - 1) * 100, 2),
                       "fill_rate": round(float(fill[k, i]), 4),
                       "accept_prob_at_optimal": round(float(Smat[k, i]), 4),
                       "is_extrapolated": bool(prices[k] > cfg["observed_max_price"]),
                       "model_right_censor_prob": round(float(Smat[cap_idx, i]), 4),
                       "observed_right_censor_rate": round(float(obs_rate.loc[int(prof.loc[i, "scarcity_level"])]), 4)}
                if with_ci:
                    prem_d = (prices[kd[i]] / ref - 1) * 100
                    rec["optimal_premium_ci_low"] = round(float(np.quantile(prem_d, a2)), 2)
                    rec["optimal_premium_ci_high"] = round(float(np.quantile(prem_d, 1 - a2)), 2)
                    rec["expected_revenue_ci_low"] = round(float(np.quantile(rev_best_d[i], a2)), 2)
                    rec["expected_revenue_ci_high"] = round(float(np.quantile(rev_best_d[i], 1 - a2)), 2)
                recs.append(rec)
        return recs

    opt = pd.DataFrame(optimal_rows(S, primary.kind, True, Sd))
    opt.to_csv(out / "q4_optimal_premium.csv", index=False, encoding="utf-8-sig")

    sens = []
    for dist, fit in fits.items():
        Smat = S if dist == primary.kind else np.stack([survival_wtp(fit, Xp, t) for t in prices])
        sens.extend(optimal_rows(Smat, dist))
    pd.DataFrame(sens).to_csv(out / "q4_distribution_sensitivity.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
