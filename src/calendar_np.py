"""Nepal festival / event calendar (approximate dates).

The forecast model uses this calendar to learn festival effects.
"""
from functools import lru_cache

import pandas as pd

# (name, date, strength) -> strength = rough weight of the sales uplift
EVENTS = [
    ("Christmas", "2024-12-25", 0.4),
    ("New Year", "2025-01-01", 0.5),
    ("Maghe Sankranti", "2025-01-14", 0.3),
    ("Valentine", "2025-02-14", 0.7),
    ("Holi", "2025-03-14", 0.3),
    ("Nepali New Year", "2025-04-14", 0.6),
    ("Teej", "2025-08-26", 0.8),
    ("Dashain", "2025-10-02", 1.6),
    ("Tihar", "2025-10-21", 1.3),
    ("Chhath", "2025-10-27", 0.3),
    ("Christmas", "2025-12-25", 0.4),
    ("New Year", "2026-01-01", 0.5),
    ("Maghe Sankranti", "2026-01-15", 0.3),
    ("Valentine", "2026-02-14", 0.7),
    ("Holi", "2026-03-03", 0.3),
    ("Nepali New Year", "2026-04-14", 0.6),
    ("Teej", "2026-09-14", 0.8),
    ("Dashain", "2026-10-21", 1.6),
    ("Tihar", "2026-11-08", 1.3),
    ("Chhath", "2026-11-15", 0.3),
    ("Christmas", "2026-12-25", 0.4),
    ("New Year", "2027-01-01", 0.5),
    ("Maghe Sankranti", "2027-01-15", 0.3),
    ("Valentine", "2027-02-14", 0.7),
    ("Holi", "2027-03-22", 0.3),
]

PRE_DAYS = 10  # shopping window before a festival


def events_df() -> pd.DataFrame:
    df = pd.DataFrame(EVENTS, columns=["event", "date", "strength"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def festival_features(dates: pd.Series) -> pd.DataFrame:
    """For each date: nearest festival, days remaining, and shopping boost."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    uniq = pd.Series(dates.unique())
    table = _festival_table(tuple(uniq)).set_index("date")
    out = table.loc[dates].reset_index()
    return out


@lru_cache(maxsize=256)
def _festival_table(dates: tuple) -> pd.DataFrame:
    ev = events_df()
    dates = pd.Series(dates)
    out = pd.DataFrame({"date": dates})
    days_to = []
    boost = []
    name = []
    for d in dates:
        diff = (ev["date"] - d).dt.days
        upcoming = diff[diff >= 0]
        if len(upcoming):
            i = upcoming.idxmin()
            days_to.append(int(diff[i]))
        else:
            i = None
            days_to.append(60)
        # shopping window: ramp-up over PRE_DAYS days before the festival
        window = ev[(diff >= 0) & (diff <= PRE_DAYS)]
        if len(window):
            j = window["date"].idxmin()
            ramp = 1 - diff[j] / (PRE_DAYS + 1)
            boost.append(float(ev.loc[j, "strength"] * ramp))
            name.append(ev.loc[j, "event"])
        else:
            boost.append(0.0)
            name.append("")
    out["days_to_festival"] = [min(x, 60) for x in days_to]
    out["festival_boost"] = boost
    out["festival"] = name
    return out
