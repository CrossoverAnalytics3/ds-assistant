"""Builds weekly_trading_read.ipynb. Observations live in obs.py, written after reading executed outputs."""
import sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from obs import OBS
except ImportError:
    OBS = {}
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip("\n")))
obs = lambda k: md(OBS.get(k, f"**Observations:** TODO_{k}"))

md("""# Weekly trading read: net bookings slowed last week. Why, and what do we do?

A lodging business reads its numbers every Monday. This week the headline is that **net booking value (NBV) growth slowed by several points**. The leader wants four lines: what happened, why, what it's worth, and what to do.

This notebook works the question the way the [thinking system](../../THINKING.md) and the playbooks lay out: check it's real, compare, decompose, split, hold rival explanations, size each one, route it. Every analysis step is a tested recipe from the library.

**The data is synthetic.** `make_data.py` generates two years of daily data by market, product (hotel, vacation rental), platform and channel, and plants several causes in the last week. The notebook doesn't read the planted list; an answer key at the end checks what the read found against what was planted.""")
md(OBS.get("summary", "## The read in four lines\n\nTODO_summary"))

md("## Setup")
code('''
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd().parents[1]))
from dsa import load_library
R = load_library().load
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

d = pd.read_csv("data/daily.csv", parse_dates=["date"])
spend = pd.read_csv("data/spend.csv", parse_dates=["date"])
d["segment"] = np.where(d["product"] == "vr", "Vacation rentals", np.where(d.market == "US", "US hotels", "Rest of world hotels"))
LW = d.date.max() - pd.Timedelta(days=6)                # Monday of the last full week
def week(df, start): return df[(df.date >= start) & (df.date < start + pd.Timedelta(days=7))]
def ly(start): return start - pd.Timedelta(days=364)    # same weekdays, 52 weeks earlier
print(f"Last week: {LW.date()} to {(LW + pd.Timedelta(days=6)).date()}; compared with {ly(LW).date()} onward")
''')

md("""## The weekly table

The same shape as a trading pack: last week's value, growth on the same seven days last year, and how that growth changed from the week before (in points). The last column is the one that says something changed.""")
code('''
def row_metrics(df, sp):
    v, b = df.visits.sum(), df.bookings.sum()
    return {"NBV ($M)": df.net_value.sum() / 1e6, "Visits (M)": v / 1e6, "Conversion (%)": b / v * 100,
            "Bookings (K)": b / 1e3, "Avg booking value ($)": df.gross_value.sum() / b,
            "Cancelled share (%)": df.cancelled_value.sum() / df.gross_value.sum() * 100,
            "Paid search spend ($M)": sp[sp.channel == "sem"].spend.sum() / 1e6,
            "Meta search spend ($M)": sp[sp.channel == "meta"].spend.sum() / 1e6}

def table(start):
    out = {}
    for name, f in [("Total", lambda x: x), ("US hotels", lambda x: x[x.segment == "US hotels"]),
                    ("Rest of world hotels", lambda x: x[x.segment == "Rest of world hotels"]),
                    ("Vacation rentals", lambda x: x[x.segment == "Vacation rentals"])]:
        out[name] = f(week(d, start)).net_value.sum() / 1e6
    return out

def pack(start):
    cur, base = row_metrics(week(d, start), week(spend, start)), row_metrics(week(d, ly(start)), week(spend, ly(start)))
    seg_c, seg_b = table(start), table(ly(start))
    rows = {f"NBV, {k} ($M)": (seg_c[k], seg_b[k]) for k in seg_c}
    rows.update({k: (cur[k], base[k]) for k in cur if k != "NBV ($M)"})
    return rows

this, prev = pack(LW), pack(LW - pd.Timedelta(days=7))
def growth(c, b, k): return (c - b) if "(%)" in k else (c / b - 1) * 100
weekly = pd.DataFrame({k: {"last week": c, "YoY (% or pts)": growth(c, b, k),
                           "YoY change vs prior week (pts)": growth(c, b, k) - growth(*prev[k], k)}
                       for k, (c, b) in this.items()}).T
weekly
''')
obs("table")

md("## Step 1. Is it real?\n\nA slowdown can be a data problem: a missing day, a late feed, a broken tag. Two checks: every day has its full set of rows, and which days sit outside their own normal (each day against the same weekday over the previous four weeks).")
code('''
rows_per_day = d.groupby("date").size()
print("Rows per day in the last two weeks:", rows_per_day[-14:].unique().tolist(), "(expected", rows_per_day.mode()[0], ")")
daily_nbv = d.groupby("date").net_value.sum()
flags = R("metric_anomaly_flag")(daily_nbv, season_length=7, n_cycles=4, z_flag=3.0)
flags.tail(10)[["actual", "expected", "deviation", "robust_z", "flagged"]]
''')
code('''
seg_daily = d.groupby(["date", "segment", "platform"]).net_value.sum().unstack(["segment", "platform"])
hits = {}
for col in seg_daily.columns:
    f = R("metric_anomaly_flag")(seg_daily[col], season_length=7, n_cycles=4, z_flag=3.0)
    hits[" / ".join(col)] = f.loc[f.index >= LW, "robust_z"].round(1).tolist()
pd.DataFrame(hits, index=[x.strftime("%a %d") for x in pd.date_range(LW, periods=7)]).T
''')
obs("real")

md("## Step 2. Compared with what?\n\nOne week's growth means little alone. The YoY growth for the last 10 weeks shows whether last week broke a trend, and which segment broke.")
code('''
weeks = [LW - pd.Timedelta(days=7 * k) for k in range(9, -1, -1)]
trend = pd.DataFrame({w.date(): {seg: week(d[d.segment == seg], w).net_value.sum() / week(d[d.segment == seg], ly(w)).net_value.sum() * 100 - 100
                                for seg in ["US hotels", "Rest of world hotels", "Vacation rentals"]} | {
                                "Total": week(d, w).net_value.sum() / week(d, ly(w)).net_value.sum() * 100 - 100} for w in weeks}).T
ax = trend.plot(figsize=(11, 3.6), marker="o"); ax.axhline(0, color="gray", lw=0.8); ax.set_ylabel("NBV growth on last year (%)")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.set_title("YoY growth by week"); plt.show()
trend.round(1).T
''')
obs("compare")

md("## Step 3. Which input moved?\n\nNBV = visits × conversion × average booking value × (1 − cancelled share). The tree recipe splits each week's YoY change into those four factors exactly. Comparing last week's split with the week before shows which factor slowed.")
code('''
def tree(start):
    def f(df):
        v, b = df.visits.sum(), df.bookings.sum()
        return {"visits": v, "conversion": b / v, "avg_booking_value": df.gross_value.sum() / b,
                "kept_share": df.net_value.sum() / df.gross_value.sum()}
    return R("metric_tree_decomposition")(f(week(d, ly(start))), f(week(d, start)))
t_now, t_prev = tree(LW), tree(LW - pd.Timedelta(days=7))
base_ly = week(d, ly(LW)).net_value.sum()
comp = pd.DataFrame({"prior week: YoY change %": t_prev["change_pct"] * 100, "last week: YoY change %": t_now["change_pct"] * 100,
                     "last week: contribution to YoY ($M)": t_now["contribution"] / 1e6})
comp
''')
obs("tree")

md("## Step 4. Where did it move?\n\nThe drill-down works on an additive gap: each segment's NBV minus its NBV on the same days last year. Comparing that gap last week with the week before shows which pieces of the business took the growth away.")
code('''
def gap_frame(start, label):
    a = week(d, start).groupby(["market", "product", "platform", "channel"]).net_value.sum()
    b = week(d, ly(start)).groupby(["market", "product", "platform", "channel"]).net_value.sum()
    g = (a - b).rename("yoy_gap").reset_index(); g["week"] = label
    g["region"] = np.where(g.market == "US", "US", "Rest of world")
    return g
gaps = pd.concat([gap_frame(LW - pd.Timedelta(days=7), "prior"), gap_frame(LW, "last")])
dd = R("metric_drop_drilldown")(gaps, "week", "prior", "last", "yoy_gap", ["market", "product", "platform", "channel"], top_n=4)
print(f"YoY gap went from ${gaps[gaps.week=='prior'].yoy_gap.sum()/1e6:,.1f}M to ${gaps[gaps.week=='last'].yoy_gap.sum()/1e6:,.1f}M: a change of ${dd['total_change']/1e6:,.1f}M")
for dim in ["market", "platform", "channel", "product"]:
    print(f"\\nby {dim}"); print((dd[dim] / [1e6, 1e6, 1e6, 1]).round(2).to_string())
''')
code('''
cross = gaps.pivot_table(index=["market", "platform"], columns="week", values="yoy_gap", aggfunc="sum")
cross["change ($M)"] = (cross["last"] - cross["prior"]) / 1e6
cross.sort_values("change ($M)")[["change ($M)"]].head(6)
''')
obs("split")

md("""## Step 5. Why? Hold the rival explanations

Three leads from the split. Each gets its own rivals before any conclusion:

- **US app:** a broken checkout (fix it), broken tracking (fix the data, the business is fine), app shoppers stopping (demand), or something else.
- **Rest of world:** demand softening this year, or last year's comparison week being unusually high (a base effect).
- **Paid search:** spend went up; did it buy bookings, and did it pull the conversion rate down by bringing different shoppers?""")
md("### 5a. US app: is checkout broken?")
code('''
us = d[d.market == "US"]
day = us.groupby(["date", "platform"]).agg(visits=("visits", "sum"), bookings=("bookings", "sum"))
day["conversion %"] = day.bookings / day.visits * 100
view = day["conversion %"].unstack().loc[LW - pd.Timedelta(days=7):]
view["app vs web"] = view.app / view.web
view.index = view.index.strftime("%a %d %b")
view.round(2)
''')
code('''
app = us[us.platform == "app"].groupby("date").agg(visits=("visits", "sum"), bookings=("bookings", "sum")).reset_index()
app["period"] = app.date.dt.strftime("%Y-%m-%d")
recent = app[app.date >= LW - pd.Timedelta(days=21)]
event = (LW + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
pb = R("before_after_placebo")(recent, "period", "bookings", "visits", event, min_side=3)
print(f"App conversion change at {event}: {pb['change']*100:+.2f} pts; rank {pb['rank']} of {pb['n_splits']} split dates; {pb['verdict']}")
print(f"App visits: {app[app.date >= pd.Timestamp(event)].visits.mean():,.0f} a day after vs {app[(app.date < pd.Timestamp(event)) & (app.date >= LW - pd.Timedelta(days=14))].visits.mean():,.0f} before")
''')
code('''
H = {"Checkout broke in the release": 0.25, "Tracking broke; bookings are fine": 0.25,
     "App shoppers stopped booking (demand)": 0.25, "Something else": 0.25}
k = list(H)
evidence = [
    {"item": "Drop starts the day of the app release (release calendar)", "source": "release calendar",
     "likelihoods": dict(zip(k, [0.9, 0.8, 0.1, 0.2]))},
    {"item": "App visits held steady while app conversion fell", "source": "Step 5a table",
     "likelihoods": dict(zip(k, [0.9, 0.9, 0.1, 0.4]))},
    {"item": "Web conversion unchanged on the same days", "source": "Step 5a table",
     "likelihoods": dict(zip(k, [0.9, 0.8, 0.3, 0.5]))},
    {"item": "Booking value comes from the booking system, not the page tag", "source": "data definitions",
     "likelihoods": dict(zip(k, [0.9, 0.1, 0.9, 0.5]))},
]
tests = [{"test": "Payment-failure logs for the app since release",
          "outcomes": {"failures spiked": dict(zip(k, [0.9, 0.05, 0.05, 0.3])), "no spike": dict(zip(k, [0.1, 0.95, 0.95, 0.7]))}}]
led = R("hypothesis_ledger")(H, evidence, tests)
print({h: round(p, 3) for h, p in led["posterior"].items()}); print("leader:", led["leader"], "| margin", round(led["leader_margin"], 2))
print("next test:", led["tests"][0])
''')
obs("app")
md("### 5b. Rest of world: softer demand, or a high comparison week?")
code('''
row = d[d.segment == "Rest of world hotels"]
weekly_row = pd.Series({w.date(): week(row, w).net_value.sum() / 1e6 for w in [LW - pd.Timedelta(days=7 * k) for k in range(60, -1, -1)]})
ly_window = weekly_row.loc[ly(LW - pd.Timedelta(days=21)).date(): ly(LW + pd.Timedelta(days=21)).date()]
ty_window = weekly_row.iloc[-6:]
print("Last year's weeks around the comparison week ($M):"); print(ly_window.round(1).to_string())
print("\\nThis year's last 6 weeks ($M):"); print(ty_window.round(1).to_string())
''')
code('''
lyd = row.groupby("date").net_value.sum()
lyflag = R("metric_anomaly_flag")(lyd, season_length=7, n_cycles=4, z_flag=3.0)
cmp_days = lyflag.loc[ly(LW): ly(LW) + pd.Timedelta(days=6)]
print("Last year's comparison week against its own normal (robust z by day):", cmp_days.robust_z.round(1).tolist())
by_market = pd.DataFrame({m: {"last week vs LY %": week(row[row.market == m], LW).net_value.sum() / week(row[row.market == m], ly(LW)).net_value.sum() * 100 - 100,
                              "last week vs LY's neighbour weeks %": week(row[row.market == m], LW).net_value.sum() /
                                  np.mean([week(row[row.market == m], ly(LW) + pd.Timedelta(days=s)).net_value.sum() for s in (-14, -7, 7, 14)]) * 100 - 100}
                          for m in ["UK", "DE", "FR", "ES", "AU"]}).T
by_market.round(1)
''')
obs("row")
md("### 5c. Paid search: did the extra spend pay, and did it change the mix?")
code('''
usw = lambda s: week(us, s).assign(wk="last" if s == LW else "prior")
both = pd.concat([usw(LW - pd.Timedelta(days=7)), usw(LW)])
both = both[both.platform == "web"]           # web only, so the app checkout problem doesn't blur the read
ch = both.groupby(["wk", "channel"])[["visits", "bookings"]].sum().reset_index()
mr = R("mix_rate_decomposition")(ch, "wk", "prior", "last", "channel", "bookings", "visits")
print({k: (round(v * 100, 3) if isinstance(v, float) else v) for k, v in mr.items() if not isinstance(v, pd.DataFrame)})
ch.pivot(index="channel", columns="wk", values="visits").assign(share_prior=lambda x: x.prior / x.prior.sum() * 100, share_last=lambda x: x["last"] / x["last"].sum() * 100).round(1)
''')
code('''
sem = us[us.channel == "sem"]
sp_us = spend[(spend.market == "US") & (spend.channel == "sem")]
prior3 = [LW - pd.Timedelta(days=7 * k) for k in (1, 2, 3)]
def wsum(df, col, s): return week(df, s)[col].sum()
extra_spend = wsum(sp_us, "spend", LW) - np.mean([wsum(sp_us, "spend", s) for s in prior3])
sem_web = sem[sem.platform == "web"]
extra_nbv_web = wsum(sem_web, "net_value", LW) - np.mean([wsum(sem_web, "net_value", s) for s in prior3])
app_share = np.mean([wsum(sem[sem.platform == "app"], "net_value", s) / wsum(sem, "net_value", s) for s in prior3])
extra_nbv = extra_nbv_web / (1 - app_share)   # gross up web to all platforms at the usual app share
TAKE = 0.13   # assumption: revenue kept per $ of NBV; replace with the real take rate
print(f"Extra paid-search spend last week: ${extra_spend/1e6:,.2f}M")
print(f"Extra paid-search NBV (web read, grossed up): about ${extra_nbv/1e6:,.2f}M, or ${extra_nbv/extra_spend:,.2f} of NBV per extra $")
print(f"At a {TAKE:.0%} take rate that's about ${extra_nbv*TAKE/1e6:,.2f}M of revenue for ${extra_spend/1e6:,.2f}M of spend;"
      f" break-even needs a take rate of {extra_spend/extra_nbv:.1%}")
''')
obs("sem")

md("## Step 6. What is each piece worth?\n\nEach cause sized in dollars of NBV, then in points of YoY growth (dollars ÷ last year's NBV for the week). What's left after the named causes is the underlying trend.")
code('''
# 1. app checkout: lost bookings on the 4 days at the app's usual conversion (prior 3 weeks, same weekday, by channel)
bug_days = pd.date_range(LW + pd.Timedelta(days=3), LW + pd.Timedelta(days=6))
ua = us[us.platform == "app"]
lost = 0.0
for dday in bug_days:
    for c in ua.channel.unique():
        hist = ua[(ua.channel == c) & ua.date.isin([dday - pd.Timedelta(days=7 * k) for k in (1, 2, 3)])]
        rate, nbv_per_booking = hist.bookings.sum() / hist.visits.sum(), hist.net_value.sum() / hist.bookings.sum()
        today = ua[(ua.channel == c) & (ua.date == dday)]
        lost += (today.visits.sum() * rate - today.bookings.sum()) * nbv_per_booking
# 2. base effect: last year's comparison week above its neighbours, in the holiday markets
base_excess = 0.0
for m in ["DE", "FR", "ES"]:
    seg = row[row.market == m]
    base_excess += week(seg, ly(LW)).net_value.sum() - np.mean([week(seg, ly(LW) + pd.Timedelta(days=s)).net_value.sum() for s in (-14, -7, 7, 14)])
ly_total = week(d, ly(LW)).net_value.sum()
g_prev = (week(d, LW - pd.Timedelta(days=7)).net_value.sum() / week(d, ly(LW - pd.Timedelta(days=7))).net_value.sum() - 1) * 100
g_now = (week(d, LW).net_value.sum() / ly_total - 1) * 100
pts = lambda x: x / ly_total * 100
waterfall = pd.Series({"Prior week's YoY growth": g_prev,
                       "US app checkout (4 days)": -pts(lost),
                       "Last year's school-holiday week (DE, FR, ES)": -pts(base_excess),
                       "Extra paid-search bookings": pts(extra_nbv)})
waterfall["Everything else (trend, noise)"] = g_now - waterfall.sum()
waterfall["Last week's YoY growth"] = g_now
print(f"Lost to the app checkout: about ${lost/1e6:,.1f}M of NBV; base effect: about ${base_excess/1e6:,.1f}M; paid search added about ${extra_nbv/1e6:,.1f}M")
waterfall.round(2).to_frame("points of YoY growth")
''')
code('''
w = waterfall.copy()
labels = ["Prior week", "US app\\ncheckout", "Last year's\\nholiday week", "Extra paid\\nsearch", "Everything\\nelse", "Last week"]
fig, ax = plt.subplots(figsize=(10, 3.8))
running = 0.0
for i, v in enumerate(w.values):
    if i in (0, len(w) - 1):
        ax.bar(i, v, color="#5470c6"); top = v; running = v
    else:
        ax.bar(i, abs(v), bottom=min(running, running + v), color="#91cc75" if v > 0 else "#ee6666")
        running += v; top = max(running, running - v)
    ax.text(i, top + 0.2, f"{v:+.1f}", ha="center", fontsize=9)
ax.set_xticks(range(len(w))); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("points of YoY growth"); ax.set_title("From the prior week's growth to last week's"); plt.show()
''')
obs("size")

md("## Step 7. So what, and who owns it?")
md(OBS.get("route", "TODO_route"))
md("## What this read doesn't prove")
md(OBS.get("limits", "TODO_limits"))
md("## Answer key: what was planted, and did the read find it?\n\nThe generator's docstring lists what it planted. The read above never used that list.")
code('''
import importlib.util
spec = importlib.util.spec_from_file_location("make_data", "make_data.py"); md_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(md_)
print(md_.__doc__)
''')
md(OBS.get("key", "TODO_key"))

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, HERE / "weekly_trading_read.ipynb"); print("wrote", len(cells), "cells")
