"""📈 Retail Sales Forecasting System: Streamlit dashboard.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ai_insights as ai
from src.calendar_np import events_df
from src.cleaning import clean_sales, load_sales
from src.features import build
from src.inventory import stock_alerts
from src.models import backtest, feature_importance, recursive_forecast, train_gbm

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Retail Sales Forecasting", page_icon="📈", layout="wide")


# ---------------- data + model (cached) ----------------
@st.cache_data(show_spinner="Cleaning data...")
def get_data(file_bytes: bytes | None):
    import io
    src = io.BytesIO(file_bytes) if file_bytes else DATA / "sales.csv"
    return clean_sales(load_sales(src))


@st.cache_resource(show_spinner="Training model...")
def get_model(df: pd.DataFrame):
    feat, codes = build(df)
    return train_gbm(feat), codes, feat


@st.cache_data(show_spinner="Building forecast...")
def get_forecast(_model, df, codes, horizon, discount=0, price_change=0, key=""):
    return recursive_forecast(_model, df, codes, horizon, discount, price_change)


@st.cache_data(show_spinner="Comparing models...")
def get_backtest(df):
    return backtest(df)


# ---------------- sidebar ----------------
st.sidebar.title("📈 Sales Forecast")
up = st.sidebar.file_uploader("Upload your sales CSV (optional)", type="csv",
                              help="Columns: date, product, qty (+ category, price, discount_pct)")
df, report = get_data(up.getvalue() if up else None)
inv_up = st.sidebar.file_uploader("Inventory CSV (optional)", type="csv",
                                  help="Columns: product, stock, lead_time_days")
inventory = pd.read_csv(inv_up) if inv_up else pd.read_csv(DATA / "inventory.csv")

horizon = st.sidebar.slider("Forecast horizon (days)", 7, 90, 30, step=7)
cats = st.sidebar.multiselect("Category", sorted(df["category"].unique()),
                              default=sorted(df["category"].unique()))
view = df[df["category"].isin(cats)]
st.sidebar.caption(f"Data: {report['date_range']} · {report['products']} products")

model, codes, feat = get_model(df)
forecast = get_forecast(model, df, codes, horizon)
fview = forecast[forecast["category"].isin(cats)]
alerts = stock_alerts(forecast, inventory, df)

# ---------------- header KPIs ----------------
st.title("📈 Retail Sales Forecasting System")
end = view["date"].max()
last30 = view[view["date"] > end - pd.Timedelta(days=30)]
prev30 = view[(view["date"] <= end - pd.Timedelta(days=30)) & (view["date"] > end - pd.Timedelta(days=60))]
growth = (last30["revenue"].sum() / max(prev30["revenue"].sum(), 1) - 1) * 100
k = st.columns(5)
k[0].metric("Revenue (last 30 days)", ai.rs(last30["revenue"].sum()), f"{growth:+.1f}%")
k[1].metric("Units (last 30 days)", f"{int(last30['qty'].sum()):,}")
k[2].metric(f"Forecast (next {horizon} days)", ai.rs(fview["forecast_revenue"].sum()))
k[3].metric("Forecast units", f"{int(fview['forecast'].sum()):,}")
k[4].metric("Stock alerts", int((alerts["status"] != "🟢 OK").sum()))

tabs = st.tabs(["📊 Overview", "🔮 Forecast", "📦 Inventory", "💰 What-if",
                "🧪 Model Comparison", "🤖 AI Insights", "🧹 Data"])

# ---------------- Overview / EDA ----------------
with tabs[0]:
    freq = st.radio("View", ["Daily", "Weekly", "Monthly"], horizontal=True, index=1)
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[freq]
    ts = (view.set_index("date").groupby("category")["revenue"].resample(rule).sum()
          .reset_index())
    fig = px.area(ts, x="date", y="revenue", color="category", title=f"{freq} revenue by category")
    for _, e in events_df().iterrows():
        if view["date"].min() <= e["date"] <= view["date"].max() and e["strength"] >= 0.7:
            fig.add_vline(x=e["date"], line_dash="dot", line_color="gray")
            fig.add_annotation(x=e["date"], y=1, yref="paper", text=e["event"],
                               showarrow=False, textangle=-90, font_size=10, xanchor="left")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    top = (view.groupby("product")[["revenue", "qty"]].sum()
           .sort_values("revenue", ascending=True).reset_index())
    c1.plotly_chart(px.bar(top, x="revenue", y="product", orientation="h",
                           title="Product-wise total revenue", color="revenue",
                           color_continuous_scale="Blues"), width="stretch")
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (view.assign(day=view["date"].dt.day_name()).groupby(["date", "day"])["revenue"].sum()
           .groupby("day").mean().reindex(days).reset_index())
    c2.plotly_chart(px.bar(dow, x="day", y="revenue", title="Average revenue by weekday"),
                    width="stretch")

    heat = (view.assign(month=view["date"].dt.strftime("%Y-%m"))
            .pivot_table(index="product", columns="month", values="qty", aggfunc="sum"))
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                              title="Heatmap: product × month (units)"), width="stretch")

# ---------------- Forecast ----------------
with tabs[1]:
    prods = ["All products"] + sorted(view["product"].unique())
    pick = st.selectbox("Product", prods)
    h = view if pick == "All products" else view[view["product"] == pick]
    f = fview if pick == "All products" else fview[fview["product"] == pick]
    hist_d = h.groupby("date")["qty"].sum().tail(120)
    fc_d = f.groupby("date")["forecast"].sum()
    fig = go.Figure()
    fig.add_scatter(x=hist_d.index, y=hist_d.values, name="Actual", line_color="#1f77b4")
    fig.add_scatter(x=hist_d.index, y=hist_d.rolling(7).mean(), name="7-day avg",
                    line=dict(color="#1f77b4", width=1, dash="dot"))
    band = 0.28  # rough band based on backtest WAPE
    fig.add_scatter(x=list(fc_d.index) + list(fc_d.index[::-1]),
                    y=list(fc_d * (1 + band)) + list((fc_d * (1 - band))[::-1]),
                    fill="toself", fillcolor="rgba(255,127,14,.15)", line_width=0,
                    name="Likely range")
    fig.add_scatter(x=fc_d.index, y=fc_d.values, name="Forecast", line=dict(color="#ff7f0e", width=3))
    fig.update_layout(title=f"{pick}: last 120 days + next {horizon} days", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    table = (fview.groupby(["category", "product"])
             .agg(units=("forecast", "sum"), revenue=("forecast_revenue", "sum")).round()
             .sort_values("revenue", ascending=False).reset_index())
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("⬇️ Forecast CSV download", fview.round(2).to_csv(index=False),
                       "forecast.csv", "text/csv")

# ---------------- Inventory ----------------
with tabs[2]:
    st.subheader("📦 Stock alerts")
    st.caption("Based on forecast demand, current stock and supplier lead time")
    for _, a in alerts[alerts["status"] != "🟢 OK"].iterrows():
        box = st.error if a["status"].startswith("🔴") else (
            st.warning if a["status"].startswith("🟠") else st.info)
        box(f"**{a['status']} | {a['product']}:** {a['action']}")
    st.dataframe(alerts, width="stretch", hide_index=True)

# ---------------- What-if ----------------
with tabs[3]:
    st.subheader("💰 What-if simulator")
    c1, c2 = st.columns(2)
    disc = c1.slider("Discount %", 0, 30, 10, step=5)
    pc = c2.slider("Price change %", -20, 30, 0, step=5)
    base_r, base_u = forecast["forecast_revenue"].sum(), forecast["forecast"].sum()
    sim = get_forecast(model, df, codes, horizon, disc, pc, key=f"{disc}-{pc}")
    sim_r, sim_u = sim["forecast_revenue"].sum(), sim["forecast"].sum()
    m = st.columns(3)
    m[0].metric("Units", f"{int(sim_u):,}", f"{(sim_u / base_u - 1) * 100:+.1f}%")
    m[1].metric("Revenue", ai.rs(sim_r), f"{(sim_r / base_r - 1) * 100:+.1f}%")
    m[2].metric("Verdict", "✅ Profitable" if sim_r > base_r else "❌ Loss")
    comp = pd.concat([
        forecast.groupby("date")["forecast_revenue"].sum().rename("Normal"),
        sim.groupby("date")["forecast_revenue"].sum().rename("Scenario")], axis=1).reset_index()
    st.plotly_chart(px.line(comp, x="date", y=["Normal", "Scenario"],
                            title="Daily revenue: normal vs scenario"), width="stretch")

# ---------------- Model comparison ----------------
with tabs[4]:
    st.subheader("🧪 Backtest: hide the last 28 days and predict them")
    scores, res = get_backtest(df)
    st.dataframe(scores, width="stretch")
    best = scores["WAPE %"].idxmin()
    st.success(f"Best model: **{best}** (accuracy {scores.loc[best, 'Accuracy %']}%)")
    daily = res.groupby("date")[["qty", "moving_avg", "seasonal_naive", "gradient_boosting"]].sum()
    st.plotly_chart(px.line(daily, title="Actual vs model predictions (total units/day)"),
                    width="stretch")
    imp = feature_importance(model, feat).head(12).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="Which features matter most?"),
                    width="stretch")

# ---------------- AI ----------------
summary = ai.data_summary(df, forecast, alerts)
with tabs[5]:
    st.subheader("🤖 AI Business Report")
    for line in ai.rule_based_report(summary):
        st.markdown(f"- {line}")
    st.divider()
    if ai.gemini_available():
        if st.button("✨ Detailed report from Gemini AI"):
            with st.spinner("AI is thinking..."):
                try:
                    st.markdown(ai.ai_report(summary))
                except Exception as e:  # noqa: BLE001
                    st.error(f"AI error: {e}")
        q = st.chat_input("Ask about your data… (e.g. How should I prepare for Dashain?)")
        if q:
            st.chat_message("user").write(q)
            with st.spinner("..."):
                try:
                    st.chat_message("assistant").write(ai.ai_chat(q, summary))
                except Exception as e:  # noqa: BLE001
                    st.error(f"AI error: {e}")
    else:
        st.info("Gemini AI chat needs a free API key: "
                "`export GEMINI_API_KEY=...` (free from aistudio.google.com). "
                "The report above works without a key.")
    with st.expander("Data summary sent to the AI"):
        st.json(summary)

# ---------------- Data ----------------
with tabs[6]:
    st.subheader("🧹 Data cleaning report")
    st.json(report)
    st.dataframe(view.tail(200), width="stretch", hide_index=True)
