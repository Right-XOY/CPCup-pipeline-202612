import numpy as np
import pandas as pd

from config import CFG, rpath
from data import SCARCITY_LABELS, quantile_label, load_data, build_intervals
from turnbull import turnbull, turnbull_survival, turnbull_quantile


def main():
    cfg = CFG["q1"]
    out = rpath(CFG["paths"]["q1_results"])
    out.mkdir(parents=True, exist_ok=True)
    ref = CFG["schema"]["reference_price"]
    df = load_data()
    low, high, censor = build_intervals(df)

    c_all = pd.Series(censor)
    rows = [{
        "scarcity_level": 0,
        "scarcity_label": "全部",
        "n": len(c_all),
        "n_left": int((c_all == "left").sum()),
        "n_interval": int((c_all == "interval").sum()),
        "n_right": int((c_all == "right").sum()),
        "pct_left": round((c_all == "left").mean() * 100, 2),
        "pct_interval": round((c_all == "interval").mean() * 100, 2),
        "pct_right": round((c_all == "right").mean() * 100, 2),
    }]
    for lvl, name in SCARCITY_LABELS.items():
        c = c_all[df["scarcity_level"].to_numpy() == lvl]
        rows.append({
            "scarcity_level": lvl,
            "scarcity_label": name,
            "n": len(c),
            "n_left": int((c == "left").sum()),
            "n_interval": int((c == "interval").sum()),
            "n_right": int((c == "right").sum()),
            "pct_left": round((c == "left").mean() * 100, 2),
            "pct_interval": round((c == "interval").mean() * 100, 2),
            "pct_right": round((c == "right").mean() * 100, 2),
        })
    pd.DataFrame(rows).to_csv(out / "q1_censoring_summary.csv", index=False, encoding="utf-8-sig")

    curve_rows = []
    quant_rows = []
    for lvl, name in SCARCITY_LABELS.items():
        mask = df["scarcity_level"].to_numpy() == lvl
        s, p = turnbull(low[mask], high[mask], cfg["turnbull_max_iter"], cfg["turnbull_tol"])
        surv = turnbull_survival(s, p, s)
        for t, sv in zip(s, surv):
            curve_rows.append({
                "scarcity_level": lvl,
                "scarcity_label": name,
                "wtp": float(t),
                "mapr_pct": round((t / ref - 1) * 100, 2),
                "survival": round(float(sv), 6),
            })
        rec = {"scarcity_level": lvl, "scarcity_label": name, "n": int(mask.sum())}
        for q in cfg["quantiles"]:
            lab = quantile_label(q).lower()
            val = turnbull_quantile(s, p, q)
            right_censored = not np.isfinite(val)
            # 分位落入右删失尾部时以最高观测价作为下界，并单独标记
            if right_censored:
                val = float(s[-1])
            rec[f"wtp_{lab}"] = float(val)
            rec[f"mapr_{lab}"] = round((val / ref - 1) * 100, 2)
            rec[f"{lab}_right_censored"] = bool(right_censored)
        quant_rows.append(rec)

    pd.DataFrame(curve_rows).to_csv(out / "q1_turnbull_curves.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quant_rows).to_csv(out / "q1_turnbull_quantiles.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
