# 📈 Retail Sales Forecasting System

AI-assisted sales forecasting for a Nepali retail shop (bags, nightwear, accessories),
built with **Python, pandas and scikit-learn**.

## ✅ Included so far: forecasting core
| File | What it does |
|------|--------------|
| `src/calendar_np.py` | Nepali festival calendar (Dashain, Tihar, Teej, Valentine…) and festival features |
| `src/data_generator.py` | Generates 2 years of realistic sales data for 15 products (`data/sales.csv`, `data/inventory.csv`) |
| `src/features.py` | Feature engineering with pandas: calendar, festival countdown/boost, lags (1/7/14/28), rolling mean/std |
| `src/models.py` | Moving Average, Seasonal Naive and Gradient Boosting (Poisson) models, recursive multi-day forecast, backtest with MAE / RMSE / WAPE, feature importance |

## 🚧 Coming next
| Part | Owner |
|------|-------|
| Data cleaning & EDA | Ajit |
| Streamlit dashboard & charts | Sugam |
| AI insights & inventory alerts | Sunil |

## 🚀 Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data_generator
```

## 👥 Team
| Member | Area |
|--------|------|
| Munni Khan | Forecasting model, feature engineering, project setup |
| Ajit | Data cleaning & EDA |
| Sugam | Dashboard & visualization |
| Sunil | AI insights & inventory alerts |
