"""Generate 2 years of realistic (synthetic) sales data for a Nepali retail shop.

With real shop data this file is not needed - just replace data/sales.csv.
Columns: date, product, category, qty, price, discount_pct
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar_np import festival_features

RNG = np.random.default_rng(42)

PRODUCTS = [
    # product, category, base daily qty, price (Rs), trend per year
    ("Black Leather Bag", "Bags", 6, 2200, 0.15),
    ("Brown Tote Bag", "Bags", 4, 1800, -0.10),
    ("Mini Sling Bag", "Bags", 7, 1200, 0.35),
    ("College Backpack", "Bags", 5, 1600, 0.05),
    ("Party Clutch", "Bags", 2, 1500, 0.20),
    ("Travel Duffel", "Bags", 2, 3200, 0.10),
    ("Silk Nightwear Set", "Nightwear", 5, 2500, 0.30),
    ("Cotton Pajama Set", "Nightwear", 8, 1400, 0.10),
    ("Red Satin Nightie", "Nightwear", 3, 1900, 0.25),
    ("Couple Nightwear", "Nightwear", 2, 3000, 0.40),
    ("Winter Fleece Set", "Nightwear", 4, 2100, 0.05),
    ("Kids Pajama", "Nightwear", 4, 900, 0.00),
    ("Wallet", "Accessories", 9, 700, 0.05),
    ("Scarf", "Accessories", 5, 600, 0.00),
    ("Hair Claw Set", "Accessories", 10, 250, 0.15),
]

# which festival affects which category the most
CATEGORY_FESTIVAL_MULT = {
    "Bags": {"Dashain": 1.3, "Tihar": 1.1, "Teej": 1.4, "Valentine": 0.8},
    "Nightwear": {"Valentine": 2.0, "Dashain": 1.0, "Tihar": 1.2, "Teej": 0.6},
    "Accessories": {"Teej": 1.3, "Tihar": 1.2, "Christmas": 1.2},
}


def generate(start="2024-12-01", end="2026-11-30") -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    fest = festival_features(dates)
    t = np.arange(len(dates)) / 365.0
    dow = dates.day_of_week.values  # 5 = Saturday (public holiday in Nepal)
    month = dates.month.values

    rows = []
    for name, cat, base, price, trend in PRODUCTS:
        # weekly pattern: Friday + Saturday sell more
        week = np.select([dow == 4, dow == 5, dow == 6], [1.25, 1.4, 1.05], 1.0)
        # season: winter fleece sells in winter, bags in wedding season (Mangsir/Falgun)
        if name == "Winter Fleece Set":
            season = np.where(np.isin(month, [11, 12, 1, 2]), 2.2, 0.35)
        elif cat == "Bags":
            season = np.where(np.isin(month, [11, 12, 2, 3]), 1.2, 1.0)
        else:
            season = 1.0 + 0.1 * np.sin(2 * np.pi * (month - 1) / 12)
        mult = np.array([
            CATEGORY_FESTIVAL_MULT.get(cat, {}).get(f, 1.0) if f else 1.0
            for f in fest["festival"]
        ])
        festival = 1 + fest["festival_boost"].values * mult
        growth = 1 + trend * t

        # occasional discount campaigns (like FB boosts)
        discount = np.where(RNG.random(len(dates)) < 0.06, RNG.choice([10, 15, 20], len(dates)), 0)
        promo = 1 + discount / 40

        lam = base * week * season * festival * growth * promo
        qty = RNG.poisson(np.clip(lam, 0.05, None))
        # stock-out / shop closed days (some missing data)
        qty = qty.astype(float)
        qty[RNG.random(len(dates)) < 0.01] = np.nan

        rows.append(pd.DataFrame({
            "date": dates, "product": name, "category": cat,
            "qty": qty, "price": price, "discount_pct": discount,
        }))

    df = pd.concat(rows, ignore_index=True)
    # a few duplicate rows (messy, like real data)
    dup = df.sample(40, random_state=1)
    return pd.concat([df, dup], ignore_index=True)


def make_inventory(sales: pd.DataFrame) -> pd.DataFrame:
    """Current stock: some products low, some high (to exercise alerts)."""
    recent = sales[sales["date"] >= sales["date"].max() - pd.Timedelta(days=29)]
    avg = recent.groupby("product")["qty"].mean()
    days_cover = RNG.choice([3, 6, 12, 25, 45, 90], size=len(avg))
    stock = (avg * days_cover).round().astype(int)
    return pd.DataFrame({"product": avg.index, "stock": stock.values,
                         "lead_time_days": RNG.choice([5, 7, 10], size=len(avg))})


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    sales = generate()
    sales.to_csv(out / "sales.csv", index=False)
    make_inventory(sales.dropna()).to_csv(out / "inventory.csv", index=False)
    print(f"sales.csv: {len(sales):,} rows | inventory.csv ready")
