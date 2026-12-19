import numpy as np
import pandas as pd

from config import CFG, rpath

SCARCITY_LABELS = {1: "余票多", 2: "余票适中", 3: "余票紧张"}


def quantile_label(q):
    return f"P{int(round(q * 100))}"
AGE_CODE = {
    "18岁以下": "age_under18",
    "25–34岁": "age_25_34",
    "35–44岁": "age_35_44",
    "45–54岁": "age_45_54",
    "55岁及以上": "age_55plus",
}
CITY_CODE = {"二线": "city_tier2", "新一线": "city_new_tier1", "一线": "city_tier1"}


def load_data():
    df = pd.read_csv(rpath(CFG["paths"]["etl_data"]), encoding="utf-8-sig")
    df["frequency_ord"] = df["frequency"].map(CFG["schema"]["frequency_map"])
    return df


def build_intervals(df):
    low = df["wtp_c_low"].astype(float).to_numpy()
    high = df["wtp_c_high"].astype(float).to_numpy()
    censor = df["censoring"].to_numpy()
    low = np.where(censor == "left", -np.inf, low)
    high = np.where(censor == "right", np.inf, high)
    return low, high, censor


def get_center(df):
    cols = ["q4_price_compare", "q5_pay_better", "frequency_ord", "q7_scarcity_recoded", "q8_sellout"]
    return {c: float(df[c].mean()) for c in cols}


def build_design(df, center, spec="main"):
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    if spec != "perception":
        X["s2"] = (df["scarcity_level"] == 2).astype(float)
        X["s3"] = (df["scarcity_level"] == 3).astype(float)
    X["price_sens"] = df["q4_price_compare"].astype(float) - center["q4_price_compare"]
    X["c_pref"] = df["q5_pay_better"].astype(float) - center["q5_pay_better"]
    X["freq"] = df["frequency_ord"].astype(float) - center["frequency_ord"]
    X["q7_scarcity"] = df["q7_scarcity_recoded"].astype(float) - center["q7_scarcity_recoded"]
    X["q8_sellout"] = df["q8_sellout"].astype(float) - center["q8_sellout"]
    if spec != "no_demographics":
        X["female"] = (df["gender"] == "女").astype(float)
        for level, code in AGE_CODE.items():
            X[code] = (df["age"] == level).astype(float)
        for level, code in CITY_CODE.items():
            X[code] = (df["city"] == level).astype(float)
    if spec in ("main", "no_demographics"):
        X["s2_x_price"] = X["s2"] * X["price_sens"]
        X["s3_x_price"] = X["s3"] * X["price_sens"]
        X["s2_x_cpref"] = X["s2"] * X["c_pref"]
        X["s3_x_cpref"] = X["s3"] * X["c_pref"]
        X["s2_x_freq"] = X["s2"] * X["freq"]
        X["s3_x_freq"] = X["s3"] * X["freq"]
    elif spec == "perception":
        X["q7_x_price"] = X["q7_scarcity"] * X["price_sens"]
        X["q7_x_cpref"] = X["q7_scarcity"] * X["c_pref"]
        X["q7_x_freq"] = X["q7_scarcity"] * X["freq"]
    return X


def base_profile(center):
    s = CFG["schema"]
    return {
        "scarcity_level": 1,
        "q4_price_compare": center["q4_price_compare"],
        "q5_pay_better": center["q5_pay_better"],
        "frequency_ord": center["frequency_ord"],
        "q7_scarcity_recoded": center["q7_scarcity_recoded"],
        "q8_sellout": center["q8_sellout"],
        "gender": s["gender_ref"],
        "age": s["age_ref"],
        "city": s["city_ref"],
    }


def profile_frame(center, rows):
    base = base_profile(center)
    recs = []
    for r in rows:
        d = dict(base)
        d.update(r)
        recs.append(d)
    return pd.DataFrame(recs)
