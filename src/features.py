"""Feature engineering: date, festival, lag ra rolling features."""
import pandas as pd

from src.calendar_np import festival_features

LAGS = [1, 7, 14, 28]
FEATURES = [
    "product_code", "category_code", "dayofweek", "is_saturday", "month",
    "dayofyear", "weekofyear", "days_to_festival", "festival_boost",
    "discount_pct", "price",
    *[f"lag_{l}" for l in LAGS], "roll_mean_7", "roll_mean_28", "roll_std_7",
]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["dayofweek"] = d.dt.day_of_week
    df["is_saturday"] = (df["dayofweek"] == 5).astype(int)
    df["month"] = d.dt.month
    df["dayofyear"] = d.dt.day_of_year
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    fest = festival_features(df["date"]).drop(columns="date")
    for c in fest:
        df[c] = fest[c].values
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["product", "date"]).copy()
    g = df.groupby("product")["qty"]
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    shifted = g.shift(1)
    df["roll_mean_7"] = shifted.groupby(df["product"]).transform(lambda s: s.rolling(7).mean())
    df["roll_mean_28"] = shifted.groupby(df["product"]).transform(lambda s: s.rolling(28).mean())
    df["roll_std_7"] = shifted.groupby(df["product"]).transform(lambda s: s.rolling(7).std())
    return df


def encode(df: pd.DataFrame, codes: dict | None = None) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    if codes is None:
        codes = {
            "product": {p: i for i, p in enumerate(sorted(df["product"].unique()))},
            "category": {c: i for i, c in enumerate(sorted(df["category"].unique()))},
        }
    df["product_code"] = df["product"].map(codes["product"])
    df["category_code"] = df["category"].map(codes["category"])
    return df, codes


def build(df: pd.DataFrame, codes: dict | None = None):
    df = add_calendar(df)
    df = add_lags(df)
    df, codes = encode(df, codes)
    return df, codes
