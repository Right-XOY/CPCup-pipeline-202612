import pandas as pd

from config import CFG, rpath
from data import load_data

LIKERT_LABELS = ["非常不同意", "不同意", "一般", "同意", "非常同意"]
SPECS = [
    ("gender", "性别", ["女", "男"]),
    ("age", "年龄", ["18岁以下", "18–24岁", "25–34岁", "35–44岁", "45–54岁", "55岁及以上"]),
    ("city", "城市", ["一线", "新一线", "二线", "三线及以下"]),
    ("frequency", "年观演频率", ["0次", "1–2次", "3–5次", "6–10次", "11次及以上"]),
    ("q4_price_compare", "比价习惯", LIKERT_LABELS),
    ("q5_pay_better", "座位溢价意愿", LIKERT_LABELS),
]
LIKERT_VARS = {"q4_price_compare", "q5_pay_better"}


def main():
    df = load_data()
    total = len(df)
    rows = []
    for var, label, cats in SPECS:
        counts = df[var].value_counts()
        likert = var in LIKERT_VARS
        mean = round(float(df[var].mean()), 2) if likert else None
        sd = round(float(df[var].std(ddof=1)), 2) if likert else None
        for i, cat in enumerate(cats, start=1):
            n = int(counts.get(i if likert else cat, 0))
            rows.append({
                "variable": var, "label": label, "category": cat, "order": i,
                "n": n, "pct": round(n / total * 100, 1), "mean": mean, "sd": sd,
            })
    out = rpath(CFG["paths"]["q0_results"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "q0_sample_profile.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
