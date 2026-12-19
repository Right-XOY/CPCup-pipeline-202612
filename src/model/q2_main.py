import json
import numpy as np
import pandas as pd
from scipy.stats import norm

from config import CFG, rpath
from data import (SCARCITY_LABELS, QUANTILE_LABELS, load_data, build_intervals,
                  get_center, build_design, profile_frame, base_profile)
from aft import fit_aft, quantile_wtp, quantile_wtp_draws, sample_params


def coef_table(fit, alpha):
    crit = norm.ppf(1 - alpha / 2)
    se = fit.se[:-1]
    z = fit.beta / se
    p = 2 * norm.sf(np.abs(z))
    return pd.DataFrame({
        "term": fit.terms,
        "coef": fit.beta,
        "se": se,
        "z": z,
        "p_value": p,
        "ci_low": fit.beta - crit * se,
        "ci_high": fit.beta + crit * se,
        "time_ratio": np.exp(fit.beta),
    })


def fit_metrics(name, fit, spec, n):
    return {
        "model": name,
        "distribution": fit.kind,
        "spec": spec,
        "n": n,
        "n_params": fit.k,
        "loglik": fit.loglik,
        "aic": fit.aic,
        "bic": fit.bic,
        "sigma": fit.sigma,
        "iterations": fit.n_iter,
        "converged": fit.converged,
    }


def main():
    cfg = CFG["q2"]
    out = rpath(CFG["paths"]["q2_results"])
    out.mkdir(parents=True, exist_ok=True)
    alpha = cfg["alpha"]
    ref = CFG["schema"]["reference_price"]
    df = load_data()
    center = get_center(df)
    low, high, _ = build_intervals(df)
    X = build_design(df, center, "main")

    fits = {}
    for dist in cfg["distributions"]:
        fits[dist] = fit_aft(X, low, high, dist)
    primary = fits[cfg["primary_dist"]]

    pd.DataFrame([fit_metrics(name, fit, "main", len(df)) for name, fit in fits.items()]).to_csv(
        out / "q2_model_fit.csv", index=False, encoding="utf-8-sig")

    coef_out = []
    for name, fit in fits.items():
        t = coef_table(fit, alpha)
        t.insert(0, "distribution", name)
        coef_out.append(t)
    pd.concat(coef_out, ignore_index=True).to_csv(
        out / "q2_coefficients.csv", index=False, encoding="utf-8-sig")

    draws = sample_params(primary, cfg["n_draws"], cfg["seed"])
    a2 = alpha / 2

    rows = [{"scarcity_level": s, "q4_price_compare": p}
            for s in SCARCITY_LABELS for p in cfg["price_sens_levels"]]
    prof = profile_frame(center, rows)
    Xp = build_design(prof, center, "main")
    pred_rows = []
    for q in cfg["quantiles"]:
        lab = QUANTILE_LABELS[q]
        est = quantile_wtp(primary, Xp, q)
        dr = quantile_wtp_draws(draws, Xp, q, primary.kind)
        lo = np.quantile(dr, a2, axis=1)
        hi = np.quantile(dr, 1 - a2, axis=1)
        for i in range(len(prof)):
            pred_rows.append({
                "scarcity_level": int(prof.loc[i, "scarcity_level"]),
                "scarcity_label": SCARCITY_LABELS[int(prof.loc[i, "scarcity_level"])],
                "price_sens": int(prof.loc[i, "q4_price_compare"]),
                "quantile": lab,
                "mapr_est": round((est[i] / ref - 1) * 100, 3),
                "mapr_ci_low": round((lo[i] / ref - 1) * 100, 3),
                "mapr_ci_high": round((hi[i] / ref - 1) * 100, 3),
                "wtp_est": round(est[i], 2),
                "wtp_ci_low": round(lo[i], 2),
                "wtp_ci_high": round(hi[i], 2),
            })
    pd.DataFrame(pred_rows).to_csv(
        out / "q2_predicted_quantiles.csv", index=False, encoding="utf-8-sig")

    het_rows = []
    trait_defs = [
        ("price_sens", "q4_price_compare", cfg["price_sens_levels"]),
        ("c_pref", "q5_pay_better", cfg["c_pref_levels"]),
        ("freq", "frequency_ord", cfg["freq_levels"]),
    ]
    het_profiles = []
    for trait, col, levels in trait_defs:
        for lv in levels:
            for s in SCARCITY_LABELS:
                het_profiles.append({
                    "trait": trait, "trait_value": lv, "scarcity_level": s,
                    "profile": {"scarcity_level": s, col: lv},
                })
    prof_het = profile_frame(center, [h["profile"] for h in het_profiles])
    Xhet = build_design(prof_het, center, "main")
    het_q = {q: quantile_wtp(primary, Xhet, q) for q in cfg["quantiles"]}
    for i, h in enumerate(het_profiles):
        het_rows.append({
            "trait": h["trait"],
            "trait_value": h["trait_value"],
            "scarcity_level": h["scarcity_level"],
            "scarcity_label": SCARCITY_LABELS[h["scarcity_level"]],
            "mapr_p25": round((het_q[0.25][i] / ref - 1) * 100, 3),
            "mapr_p50": round((het_q[0.5][i] / ref - 1) * 100, 3),
            "mapr_p75": round((het_q[0.75][i] / ref - 1) * 100, 3),
        })
    pd.DataFrame(het_rows).to_csv(
        out / "q2_heterogeneity_quantiles.csv", index=False, encoding="utf-8-sig")

    me_rows = []

    def add_me(kind, term, modifier, value, est, ci_low, ci_high):
        me_rows.append({
            "type": kind, "term": term, "modifier": modifier, "modifier_value": value,
            "est_pp": round(est, 3), "ci_low": round(ci_low, 3), "ci_high": round(ci_high, 3),
        })

    def sample_ame(X_base, X_cf):
        Xb = np.asarray(X_base, float)
        Xc = np.asarray(X_cf, float)
        est = (quantile_wtp(primary, Xc, 0.5).mean() - quantile_wtp(primary, Xb, 0.5).mean()) / ref * 100
        mb = quantile_wtp_draws(draws, Xb, 0.5, primary.kind).mean(axis=0)
        mc = quantile_wtp_draws(draws, Xc, 0.5, primary.kind).mean(axis=0)
        diff = (mc - mb) / ref * 100
        return est, float(np.quantile(diff, a2)), float(np.quantile(diff, 1 - a2))

    cf_s = {}
    for s in SCARCITY_LABELS:
        d = df.copy()
        d["scarcity_level"] = s
        cf_s[s] = build_design(d, center, "main")
    for s, term in [(2, "scarcity_s2_vs_s1"), (3, "scarcity_s3_vs_s1")]:
        add_me("ame", term, "overall", np.nan, *sample_ame(cf_s[1], cf_s[s]))

    for col, term in [("q4_price_compare", "price_sens_plus1"),
                      ("q5_pay_better", "c_pref_plus1"),
                      ("frequency_ord", "freq_plus1"),
                      ("q7_scarcity_recoded", "q7_scarcity_plus1"),
                      ("q8_sellout", "q8_sellout_plus1")]:
        d = df.copy()
        d[col] = d[col].astype(float) + 1
        add_me("ame", term, "overall", np.nan, *sample_ame(X, build_design(d, center, "main")))

    d_f = df.copy()
    d_f["gender"] = "女"
    d_m = df.copy()
    d_m["gender"] = "男"
    add_me("ame", "female_vs_male", "overall", np.nan,
           *sample_ame(build_design(d_m, center, "main"), build_design(d_f, center, "main")))

    n_sc = len(SCARCITY_LABELS)
    for ti, (trait, col, levels) in enumerate(trait_defs):
        for li, lv in enumerate(levels):
            idx = {s: (ti * len(levels) + li) * n_sc + (s - 1) for s in SCARCITY_LABELS}
            for s, term in [(2, "scarcity_s2_vs_s1"), (3, "scarcity_s3_vs_s1")]:
                x1 = Xhet.iloc[[idx[1]]]
                xs = Xhet.iloc[[idx[s]]]
                est = (quantile_wtp(primary, xs, 0.5)[0] - quantile_wtp(primary, x1, 0.5)[0]) / ref * 100
                w1 = quantile_wtp_draws(draws, x1, 0.5, primary.kind)[0]
                ws = quantile_wtp_draws(draws, xs, 0.5, primary.kind)[0]
                diff = (ws - w1) / ref * 100
                add_me("heterogeneity", term, trait, lv, est,
                       float(np.quantile(diff, a2)), float(np.quantile(diff, 1 - a2)))

    pd.DataFrame(me_rows).to_csv(
        out / "q2_marginal_effects.csv", index=False, encoding="utf-8-sig")

    robust_fits = {"main_lognormal": (primary, "main", len(df))}
    robust_fits["main_weibull"] = (fits["weibull"], "main", len(df))

    mask = (df["duration_sec"] >= cfg["duration_min"]).to_numpy()
    fit_drop = fit_aft(build_design(df[mask], center, "main"), low[mask], high[mask], "lognormal")
    robust_fits["drop_speeders"] = (fit_drop, "main", int(mask.sum()))

    fit_nd = fit_aft(build_design(df, center, "no_demographics"), low, high, "lognormal")
    robust_fits["no_demographics"] = (fit_nd, "no_demographics", len(df))

    fit_add = fit_aft(build_design(df, center, "additive"), low, high, "lognormal")
    robust_fits["additive"] = (fit_add, "additive", len(df))

    fit_per = fit_aft(build_design(df, center, "perception"), low, high, "lognormal")
    robust_fits["perception_only"] = (fit_per, "perception", len(df))

    pd.DataFrame([fit_metrics(name, f, sp, n) for name, (f, sp, n) in robust_fits.items()]).to_csv(
        out / "q2_robustness_models.csv", index=False, encoding="utf-8-sig")

    rob_coefs = []
    for name, (f, _, _) in robust_fits.items():
        t = coef_table(f, alpha)
        t.insert(0, "model", name)
        rob_coefs.append(t)
    pd.concat(rob_coefs, ignore_index=True).to_csv(
        out / "q2_robustness_coefs.csv", index=False, encoding="utf-8-sig")

    meta = {
        "primary_dist": primary.kind,
        "terms": primary.terms,
        "center": center,
        "baseline": base_profile(center),
        "reference_price": ref,
        "alpha": alpha,
        "n_draws": cfg["n_draws"],
        "seed": cfg["seed"],
    }
    (out / "q2_model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
