"""Data load + cleaning (pandas)."""
import pandas as pd

REQUIRED = {"date", "product", "qty"}


def load_sales(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")
    return df


def clean_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean daily product-level df, cleaning report)."""
    report = {"rows_in": len(df)}
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    report["bad_dates"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date", "product"])

    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    if "category" not in df:
        df["category"] = "General"
    if "price" not in df:
        df["price"] = 0.0
    if "discount_pct" not in df:
        df["discount_pct"] = 0

    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    report["missing_qty"] = int(df["qty"].isna().sum())
    df.loc[df["qty"] < 0, "qty"] = pd.NA

    # one row per product per day
    df = (df.groupby(["date", "product"], as_index=False)
            .agg(category=("category", "first"), qty=("qty", "sum"),
                 price=("price", "mean"), discount_pct=("discount_pct", "max")))

    # complete date range for every product, interpolate missing days
    full = pd.MultiIndex.from_product(
        [pd.date_range(df["date"].min(), df["date"].max()), df["product"].unique()],
        names=["date", "product"])
    df = df.set_index(["date", "product"]).reindex(full).reset_index()
    df["category"] = df.groupby("product")["category"].transform(lambda s: s.ffill().bfill())
    df["price"] = df.groupby("product")["price"].transform(lambda s: s.ffill().bfill())
    df["discount_pct"] = df["discount_pct"].fillna(0)
    df["qty"] = df.groupby("product")["qty"].transform(
        lambda s: s.interpolate(limit_direction="both")).round()

    df["revenue"] = df["qty"] * df["price"] * (1 - df["discount_pct"] / 100)
    report["rows_out"] = len(df)
    report["products"] = df["product"].nunique()
    report["date_range"] = f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d}"
    return df.sort_values(["product", "date"]).reset_index(drop=True), report
