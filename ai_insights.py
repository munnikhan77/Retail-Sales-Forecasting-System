"""AI insights.

- A rule-based "smart report" always works (no internet/API needed).
- If GEMINI_API_KEY is set, Google Gemini (free tier) writes a detailed
  report and lets you chat with your data.
"""
import json
import os
import urllib.request

import pandas as pd

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def rs(x: float) -> str:
    if x >= 1e5:
        return f"Rs {x / 1e5:.2f} lakh"
    return f"Rs {x:,.0f}"


def data_summary(hist: pd.DataFrame, forecast: pd.DataFrame, alerts: pd.DataFrame) -> dict:
    """Compact summary sent to the AI (not the full dataset)."""
    end = hist["date"].max()
    last30 = hist[hist["date"] > end - pd.Timedelta(days=30)]
    prev30 = hist[(hist["date"] <= end - pd.Timedelta(days=30)) &
                  (hist["date"] > end - pd.Timedelta(days=60))]
    ly = hist[(hist["date"] > end - pd.Timedelta(days=395)) &
              (hist["date"] <= end - pd.Timedelta(days=365))]
    by_prod_30 = last30.groupby("product")["revenue"].sum().sort_values(ascending=False)
    growth = (last30.groupby("product")["qty"].sum() /
              prev30.groupby("product")["qty"].sum().replace(0, 1) - 1) * 100
    fc_cat = forecast.groupby("category")["forecast_revenue"].sum()
    hist_cat = last30.groupby("category")["revenue"].sum()
    return {
        "data_until": f"{end:%Y-%m-%d}",
        "revenue_last_30d": round(last30["revenue"].sum()),
        "revenue_prev_30d": round(prev30["revenue"].sum()),
        "revenue_same_period_last_year": round(ly["revenue"].sum()),
        "forecast_days": int(forecast["date"].nunique()),
        "forecast_revenue": round(forecast["forecast_revenue"].sum()),
        "forecast_units": round(forecast["forecast"].sum()),
        "top_products_30d": by_prod_30.head(5).round().to_dict(),
        "fastest_growing": growth.sort_values(ascending=False).head(3).round(1).to_dict(),
        "declining": growth.sort_values().head(3).round(1).to_dict(),
        "category_forecast_vs_last30": {
            c: {"forecast": round(fc_cat.get(c, 0)), "last30": round(hist_cat.get(c, 0))}
            for c in fc_cat.index},
        "best_weekday": hist.groupby(hist["date"].dt.day_name())["revenue"].mean().idxmax(),
        "stock_alerts": alerts[alerts["status"] != "🟢 OK"][
            ["product", "status", "action"]].to_dict("records"),
    }


def rule_based_report(s: dict) -> list[str]:
    lines = []
    chg = (s["revenue_last_30d"] / max(s["revenue_prev_30d"], 1) - 1) * 100
    word = "up 📈" if chg >= 0 else "down 📉"
    lines.append(f"Sales in the last 30 days: **{rs(s['revenue_last_30d'])}**, "
                 f"**{abs(chg):.0f}% {word}** vs the previous 30 days.")
    if s["revenue_same_period_last_year"]:
        yoy = (s["revenue_last_30d"] / s["revenue_same_period_last_year"] - 1) * 100
        lines.append(f"Compared with the same period last year: **{yoy:+.0f}%**.")
    lines.append(f"Expected sales over the next **{s['forecast_days']} days**: ~**{s['forecast_units']:,} units** "
                 f"(≈ {rs(s['forecast_revenue'])}).")
    top = next(iter(s["top_products_30d"]))
    lines.append(f"Top revenue product: **{top}** 🏆")
    g = next(iter(s["fastest_growing"].items()))
    lines.append(f"Fastest growing: **{g[0]}** ({g[1]:+.0f}%). Increase stock and ad spend.")
    d = next(iter(s["declining"].items()))
    if d[1] < -10:
        lines.append(f"Demand for **{d[0]}** fell {abs(d[1]):.0f}%. Consider an offer or bundle.")
    for cat, v in s["category_forecast_vs_last30"].items():
        if v["last30"]:
            r = (v["forecast"] / v["last30"] - 1) * 100
            if abs(r) > 15:
                lines.append(f"**{cat}** may change {r:+.0f}% in the coming period (season/festival effect).")
    lines.append(f"**{s['best_weekday']}** is the best sales day. Run ads/boosts just before it.")
    urgent = [a for a in s["stock_alerts"] if a["status"].startswith("🔴")]
    if urgent:
        lines.append("⚠️ Urgent stock: " + ", ".join(a["product"] for a in urgent))
    return lines


def gemini_available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def ask_gemini(prompt: str, timeout: int = 40) -> str:
    key = os.environ["GEMINI_API_KEY"]
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{GEMINI_MODEL}:generateContent")
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data["candidates"][0]["content"]["parts"][0]["text"]


SYSTEM = ("You are a data analyst for a retail shop in Nepal (bags, nightwear, accessories). "
          "Answer in English, in short bullet points with numbers, and give practical advice. "
          "Do not invent anything that is not in the data.")


def ai_report(s: dict) -> str:
    return ask_gemini(f"{SYSTEM}\n\nShop data summary:\n{json.dumps(s, ensure_ascii=False)}\n\n"
                      "Write a 5-7 bullet business report and an action plan for next week.")


def ai_chat(question: str, s: dict) -> str:
    return ask_gemini(f"{SYSTEM}\n\nData summary:\n{json.dumps(s, ensure_ascii=False)}\n\n"
                      f"Question: {question}")
