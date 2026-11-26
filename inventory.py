"""Stock alerts: combine the forecast with current stock."""
import numpy as np
import pandas as pd


def stock_alerts(forecast: pd.DataFrame, inventory: pd.DataFrame,
                 history: pd.DataFrame, safety_days: int = 3) -> pd.DataFrame:
    fc = forecast.sort_values("date")
    out = []
    for _, inv in inventory.iterrows():
        f = fc[fc["product"] == inv["product"]]
        if f.empty:
            continue
        cum = f["forecast"].cumsum().values
        days_left = int(np.searchsorted(cum, inv["stock"])) if cum[-1] > inv["stock"] else None
        lead = int(inv.get("lead_time_days", 7))
        demand_cover = f["forecast"].head(lead + safety_days + 14).sum()
        reorder_qty = max(0, int(np.ceil(demand_cover - inv["stock"])))

        last90 = history[(history["product"] == inv["product"]) &
                         (history["date"] > history["date"].max() - pd.Timedelta(days=90))]
        daily = f["forecast"].mean()

        if days_left is not None and days_left <= lead:
            status, msg = "🔴 Urgent", f"Runs out in {days_left} days, order {reorder_qty} now"
        elif days_left is not None and days_left <= lead + safety_days + 7:
            status, msg = "🟠 Order soon", f"Runs out in ~{days_left} days, plan to order {reorder_qty}"
        elif inv["stock"] > daily * 60:
            status, msg = "💤 Overstock", f"{int(inv['stock'] / max(daily, .01))} days of stock on hand, run a discount/boost"
        else:
            status, msg = "🟢 OK", "Stock is fine"
        out.append({
            "product": inv["product"], "stock": int(inv["stock"]),
            "daily_forecast": round(daily, 1),
            "days_left": str(days_left) if days_left is not None else f">{len(f)}",
            "lead_time": lead, "reorder_qty": reorder_qty,
            "sold_last_90d": int(last90["qty"].sum()), "status": status, "action": msg,
        })
    order = {"🔴 Urgent": 0, "🟠 Order soon": 1, "💤 Overstock": 2, "🟢 OK": 3}
    return pd.DataFrame(out).sort_values("status", key=lambda s: s.map(order)).reset_index(drop=True)
