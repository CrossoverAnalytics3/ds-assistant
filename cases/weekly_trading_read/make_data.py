"""Synthetic daily data for an online lodging business, with known causes planted in the last week.

    python make_data.py            # writes data/daily.csv and data/spend.csv (git-ignored)

Grain: one row per day x market x product x platform x channel. Every number is synthetic.
What's planted (the case notebook has to find these without being told):
  1. A US app release on the Thursday of the last week breaks checkout for 4 days (app conversion x0.70).
  2. US paid-search spend steps up 40% for the last week; paid-search visits +35%, a little less
     likely to book than before, and paid search books below other channels anyway.
  3. Last year's comparison week had autumn school holidays in Germany, France and Spain (hotel demand
     x1.18). This year the same holidays fell 2 weeks earlier.
  4. Vacation rentals grow about 23% a year throughout (21% more stays, prices up about 2%).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data"
LAST_WEEK = pd.Timestamp("2026-10-19")            # Monday of the week being read
START = pd.Timestamp("2024-10-07")


def main(seed=7):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, LAST_WEEK + pd.Timedelta(days=6))
    markets = {"US": 0.55, "UK": 0.10, "DE": 0.10, "FR": 0.08, "ES": 0.07, "AU": 0.10}
    growth = {"US": 0.085, "UK": 0.01, "DE": 0.01, "FR": 0.01, "ES": 0.01, "AU": 0.02}   # yearly, hotels
    products = {"hotel": 0.94, "vr": 0.06}
    platforms = {"app": 0.40, "web": 0.60}
    channels = {"direct": 0.35, "organic": 0.25, "sem": 0.25, "meta": 0.15}
    conv = {"direct": 0.090, "organic": 0.060, "sem": 0.045, "meta": 0.070}
    conv_platform = {"app": 1.20, "web": 0.88}
    abv = {"hotel": 310.0, "vr": 640.0}
    cancel = {"hotel": 0.22, "vr": 0.15}
    nights = {"hotel": 2.4, "vr": 5.1}
    weekday = np.array([1.00, 0.98, 0.97, 1.00, 1.04, 0.95, 1.06])
    base_visits = 2_400_000                         # a day, all segments, at the start

    t = (days - START).days.to_numpy() / 365.25
    season = 1 + 0.10 * np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 80) / 365.25)
    wk = weekday[days.dayofweek.to_numpy()]
    last = (days >= LAST_WEEK).astype(float)
    bug = ((days >= LAST_WEEK + pd.Timedelta(days=3)) & (days <= LAST_WEEK + pd.Timedelta(days=6))).astype(float)
    ly_holiday = ((days >= LAST_WEEK - pd.Timedelta(days=364)) & (days <= LAST_WEEK - pd.Timedelta(days=358))).astype(float)
    ty_holiday = ((days >= LAST_WEEK - pd.Timedelta(days=14)) & (days <= LAST_WEEK - pd.Timedelta(days=8))).astype(float)

    rows, spend_rows = [], []
    for m, mw in markets.items():
        for p, pw in products.items():
            g = 0.21 if p == "vr" else growth[m]
            trend = (1 + g) ** t
            hol = 1 + 0.18 * (ly_holiday + ty_holiday) if (m in ("DE", "FR", "ES") and p == "hotel") else 1.0
            for pl, plw in platforms.items():
                for c, cw in channels.items():
                    v = base_visits * mw * pw * plw * cw * trend * season * wk * hol
                    cr = np.full(len(days), conv[c] * conv_platform[pl])
                    if m == "US" and c == "sem":
                        v = v * (1 + 0.35 * last)
                        cr = cr * (1 - 0.03 * last)
                    if m == "US" and pl == "app":
                        cr = cr * (1 - 0.30 * bug)
                    v = v * rng.lognormal(0, 0.02, len(days))
                    visits = rng.poisson(v)
                    bookings = rng.binomial(visits, np.clip(cr, 0, 1))
                    price = abv[p] * (0.92 if m != "US" else 1.0) * (1 + 0.02 * t)
                    gbv = bookings * price * rng.lognormal(0, 0.03, len(days))
                    canc = gbv * cancel[p] * rng.lognormal(0, 0.05, len(days))
                    rows.append(pd.DataFrame({"date": days, "market": m, "product": p, "platform": pl, "channel": c,
                                              "visits": visits, "bookings": bookings,
                                              "room_nights": np.round(bookings * nights[p] * rng.lognormal(0, 0.03, len(days))),
                                              "gross_value": gbv.round(2), "cancelled_value": canc.round(2)}))
        for c, cpc in (("sem", 1.10), ("meta", 0.60)):
            sel = [r for r in rows if r["market"].iat[0] == m and r["channel"].iat[0] == c]
            v = sum(r["visits"].to_numpy() for r in sel)
            cost = v * cpc * (1 + 0.04 * (m == "US" and c == "sem") * last)     # paid search gets dearer per visit
            spend_rows.append(pd.DataFrame({"date": days, "market": m, "channel": c, "spend": cost.round(2)}))
    d = pd.concat(rows, ignore_index=True)
    d["net_value"] = (d.gross_value - d.cancelled_value).round(2)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "daily.csv", index=False)
    pd.concat(spend_rows, ignore_index=True).to_csv(OUT / "spend.csv", index=False)
    print(f"wrote {len(d):,} rows, {days[0].date()} to {days[-1].date()}")


if __name__ == "__main__":
    main()
