"""Forecasting models + evaluation.

1. Moving Average (baseline)
2. Seasonal Naive (same weekday last week)
3. Gradient Boosting (ML, learns all products together)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import FEATURES, LAGS, build


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    mae = np.abs(err).mean()
    rmse = np.sqrt((err ** 2).mean())
    # WAPE: total error / total sales (MAPE breaks on zero-sales days)
    wape = np.abs(err).sum() / max(y_true.sum(), 1) * 100
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "WAPE %": round(wape, 1),
            "Accuracy %": round(100 - wape, 1)}


def train_gbm(train_feat: pd.DataFrame) -> HistGradientBoostingRegressor:
    data = train_feat.dropna(subset=FEATURES + ["qty"])
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=400, learning_rate=0.05,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=0,
        categorical_features=[FEATURES.index("product_code"), FEATURES.index("category_code")],
    )
    model.fit(data[FEATURES], data["qty"])
    return model


def recursive_forecast(model, history: pd.DataFrame, codes: dict, horizon: int,
                       discount_pct: float = 0, price_change_pct: float = 0) -> pd.DataFrame:
    """Predict day by day, feeding each prediction back in as a lag."""
    hist = history[["date", "product", "category", "qty", "price", "discount_pct"]].copy()
    last_date = hist["date"].max()
    meta = hist.sort_values("date").groupby("product").last()[["category", "price"]]
    need = max(LAGS) + 30
    hist = hist[hist["date"] > last_date - pd.Timedelta(days=need)]

    preds = []
    for step in range(1, horizon + 1):
        day = last_date + pd.Timedelta(days=step)
        new = pd.DataFrame({
            "date": day, "product": meta.index, "category": meta["category"].values,
            "qty": np.nan, "price": meta["price"].values * (1 + price_change_pct / 100),
            "discount_pct": discount_pct,
        })
        frame = pd.concat([hist, new], ignore_index=True)
        feat, _ = build(frame, codes)
        row = feat[feat["date"] == day]
        yhat = np.clip(model.predict(row[FEATURES]), 0, None)
        # price elasticity: higher price lowers demand (rough -1.2)
        yhat = yhat * (1 + price_change_pct / 100) ** -1.2
        new["qty"] = yhat
        hist = pd.concat([hist, new], ignore_index=True)
        preds.append(new[["date", "product", "category", "qty", "price"]])
    out = pd.concat(preds, ignore_index=True).rename(columns={"qty": "forecast"})
    out["forecast_revenue"] = out["forecast"] * out["price"] * (1 - discount_pct / 100)
    return out


def backtest(df: pd.DataFrame, test_days: int = 28):
    """Hold out the last `test_days` and compare 3 models."""
    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train, test = df[df["date"] <= cutoff], df[df["date"] > cutoff]

    feat, codes = build(train)
    model = train_gbm(feat)
    gbm = recursive_forecast(model, train, codes, test_days)

    # baselines
    last7 = train[train["date"] > cutoff - pd.Timedelta(days=7)]
    ma = last7.groupby("product")["qty"].mean().rename("ma")
    week_pattern = last7.set_index(["product", last7["date"].dt.day_of_week])["qty"]

    res = test[["date", "product", "qty"]].merge(
        gbm[["date", "product", "forecast"]], on=["date", "product"])
    res["moving_avg"] = res["product"].map(ma)
    res["seasonal_naive"] = [week_pattern.get((p, d.day_of_week), np.nan)
                             for p, d in zip(res["product"], res["date"])]
    res = res.rename(columns={"forecast": "gradient_boosting"})

    scores = pd.DataFrame({
        "Moving Average": metrics(res["qty"], res["moving_avg"]),
        "Seasonal Naive": metrics(res["qty"], res["seasonal_naive"]),
        "Gradient Boosting (ML)": metrics(res["qty"], res["gradient_boosting"]),
    }).T
    return scores, res


def feature_importance(model, feat: pd.DataFrame, n: int = 3000) -> pd.Series:
    from sklearn.inspection import permutation_importance
    data = feat.dropna(subset=FEATURES + ["qty"]).sample(n, random_state=0)
    r = permutation_importance(model, data[FEATURES], data["qty"], n_repeats=3, random_state=0)
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
