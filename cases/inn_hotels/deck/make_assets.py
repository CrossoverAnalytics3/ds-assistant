"""Re-create the low-code template's analysis and write every number and chart the deck uses.

Run from this folder:  python make_assets.py   (needs ../INNHotelsGroup.csv)
Outputs: assets/*.svg and assets/numbers.json
"""
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import make_scorer

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "assets"
OUT.mkdir(exist_ok=True)

# ---------- chart style (reference palette, light mode) ----------
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8bcc4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 13, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", transparent=False)
    plt.close(fig)


def rate_bars(labels, rates, counts, name, highlight=None, overall=None, size=(7.2, 3.6), fmt="{:.0%}"):
    """One bar per category; each x label carries the category and its count (n)."""
    fig, ax = plt.subplots(figsize=size)
    colors = [ORANGE if (highlight and l in highlight) else BLUE for l in labels]
    ticks = [f"{l}\nn={n:,}" if n is not None else str(l) for l, n in zip(labels, counts)]
    bars = ax.bar(ticks, rates, color=colors, width=0.62)
    for b, r in zip(bars, rates):
        ax.annotate(fmt.format(r), (b.get_x() + b.get_width() / 2, r), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=12, color=TEXT)
    if overall is not None:
        ax.axhline(overall, color=TEXT2, linestyle="--", linewidth=1)  # explained in the slide caption
    ax.set_ylim(0, max(rates) * 1.22 + 0.01)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", length=0, labelsize=11)
    save(fig, name)


# ---------- data, exactly as the template prepares it ----------
data = pd.read_csv(HERE.parent / "INNHotelsGroup.csv").drop(columns="Booking_ID")
N = {}
N["rows"], N["cols"] = len(data), data.shape[1] + 1
raw_price_zero = data.loc[data.avg_price_per_room == 0, "market_segment_type"].value_counts().to_dict()
q1, q3 = data["avg_price_per_room"].quantile([0.25, 0.75])
whisker = q3 + 1.5 * (q3 - q1)
N["price_whisker"] = round(float(whisker), 2)
N["price_capped_rows"] = int((data["avg_price_per_room"] >= 500).sum())
data.loc[data["avg_price_per_room"] >= 500, "avg_price_per_room"] = whisker
N["children_fixed_rows"] = int(data["no_of_children"].isin([9, 10]).sum())
data["no_of_children"] = data["no_of_children"].replace([9, 10], 3)
data["booking_status"] = (data["booking_status"] == "Canceled").astype(int)
y = data["booking_status"]
N["cancel_rate"] = float(y.mean())
N["canceled"] = int(y.sum())
N["price_zero"] = raw_price_zero

# ---------- EDA numbers and charts ----------
seg = data.groupby("market_segment_type")["booking_status"].agg(["mean", "size"]).sort_values("size", ascending=False)
N["segment"] = {k: {"rate": float(r), "n": int(n), "share": float(n / len(data))} for k, (r, n) in seg.iterrows()}
rate_bars(seg.index.tolist(), seg["mean"].tolist(), seg["size"].tolist(), "seg_rate",
          highlight=["Online"], overall=N["cancel_rate"])

bands = pd.cut(data.lead_time, [-1, 7, 30, 90, 180, 270, 450],
               labels=["0-7", "8-30", "31-90", "91-180", "181-270", "271+"])
lb = y.groupby(bands, observed=True).agg(["mean", "size"])
N["lead_bands"] = {str(k): {"rate": float(r), "n": int(n)} for k, (r, n) in lb.iterrows()}
N["lead_median"] = {"canceled": float(data.loc[y == 1, "lead_time"].median()),
                    "not": float(data.loc[y == 0, "lead_time"].median())}
rate_bars(lb.index.tolist(), lb["mean"].tolist(), lb["size"].tolist(), "lead_rate",
          highlight=["181-270", "271+"], overall=N["cancel_rate"])

req = data.groupby(data.no_of_special_requests.clip(upper=3))["booking_status"].agg(["mean", "size"])
N["requests"] = {int(k): {"rate": float(r), "n": int(n)} for k, (r, n) in req.iterrows()}
rate_bars(["0", "1", "2", "3+"], req["mean"].tolist(), req["size"].tolist(), "req_rate",
          highlight=["0"], overall=N["cancel_rate"])

rep = data.groupby("repeated_guest")["booking_status"].agg(["mean", "size"])
N["repeat"] = {"new": float(rep.loc[0, "mean"]), "repeat": float(rep.loc[1, "mean"]), "n_repeat": int(rep.loc[1, "size"]),
               "share_repeat": float(rep.loc[1, "size"] / len(data))}
park = data.groupby("required_car_parking_space")["booking_status"].mean()
N["parking"] = {"no": float(park[0]), "yes": float(park[1])}
meal = data.groupby("type_of_meal_plan")["booking_status"].agg(["mean", "size"])
N["meal"] = {k: {"rate": float(r), "n": int(n)} for k, (r, n) in meal.iterrows()}

month = data.groupby("arrival_month")["booking_status"].agg(["mean", "size"])
N["month"] = {int(k): {"rate": float(r), "n": int(n)} for k, (r, n) in month.iterrows()}
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
axes[0].bar(month.index, month["size"], color=BLUE, width=0.62)
axes[0].set_ylabel("bookings")
for m in month["size"].nlargest(3).index:
    axes[0].annotate(f"{month.loc[m, 'size']:,}", (m, month.loc[m, "size"]), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=10)
axes[0].set_ylim(0, month["size"].max() * 1.25)
axes[1].plot(month.index, month["mean"], color=ORANGE, linewidth=2, marker="o", markersize=6)
axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[1].set_ylabel("cancellation rate")
for m in [1, 7, 12]:
    axes[1].annotate(f"{month.loc[m, 'mean']:.0%}", (m, month.loc[m, "mean"]), xytext=(0, 7),
                     textcoords="offset points", ha="center", fontsize=10)
axes[1].set_ylim(0, 0.6)
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
axes[1].tick_params(axis="x", length=0)
fig.tight_layout()
save(fig, "month")
N["year"] = {int(k): float(v) for k, v in data[data.arrival_month >= 7].groupby("arrival_year")["booking_status"].mean().items()}

price_seg = data.groupby("market_segment_type")["avg_price_per_room"].median().sort_values(ascending=False)
N["price_seg_median"] = {k: float(v) for k, v in price_seg.items()}
N["price_median"] = {"canceled": float(data.loc[y == 1, "avg_price_per_room"].median()),
                     "not": float(data.loc[y == 0, "avg_price_per_room"].median())}
price_month = data.groupby("arrival_month")["avg_price_per_room"].mean()
N["price_month"] = {int(k): float(v) for k, v in price_month.items()}
fig, ax = plt.subplots(figsize=(5.6, 3.4))
b = ax.bar(price_seg.index, price_seg.values, color=[ORANGE if s == "Online" else BLUE for s in price_seg.index], width=0.62)
for bar, v in zip(b, price_seg.values):
    ax.annotate(f"€{v:.0f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=12)
ax.set_ylim(0, price_seg.max() * 1.22)
ax.set_ylabel("median price per night")
ax.tick_params(axis="x", length=0)
save(fig, "price_seg")

# ---------- logistic regression, as in the template ----------
X = pd.get_dummies(sm.add_constant(data.drop(columns="booking_status")), drop_first=True, dtype=float)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1)
N["split"] = {"train": len(X_train), "test": len(X_test), "train_rate": float(y_train.mean()), "test_rate": float(y_test.mean())}
lg = sm.Logit(y_train, X_train).fit(disp=False)
N["lg_first_converged"] = bool(lg.mle_retvals["converged"])
cols = X_train.columns.tolist()
while cols:
    m = sm.Logit(y_train, X_train[cols]).fit(disp=False)
    if m.pvalues.max() > 0.05:
        cols.remove(m.pvalues.idxmax())
    else:
        break
lg1 = sm.Logit(y_train, X_train[cols]).fit(disp=False)
N["lg_dropped"] = [c for c in X_train.columns if c not in cols]
N["lg_n_features"] = len(cols) - 1
N["pseudo_r2"] = float(lg1.prsquared)
odds = (np.exp(lg1.params) - 1).drop("const")
N["odds_pct"] = {k: float(v) for k, v in odds.items()}

nice = {"repeated_guest": "Repeat guest", "required_car_parking_space": "Needs parking",
        "market_segment_type_Offline": "Offline segment", "no_of_special_requests": "Each special request",
        "market_segment_type_Corporate": "Corporate segment", "no_of_previous_cancellations": "Each previous cancellation",
        "type_of_meal_plan_Not Selected": "No meal plan", "no_of_weekend_nights": "Each weekend night",
        "arrival_year": "Arrival year (2018 vs 2017)", "no_of_children": "Each child"}
show = odds[[k for k in nice if k in odds.index]].sort_values()
fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.barh([nice[k] for k in show.index], show.values * 100, color=[ORANGE if v > 0 else BLUE for v in show.values], height=0.6)
for i, v in enumerate(show.values * 100):
    ax.annotate(f"{v:+.0f}%", (v, i), xytext=(6 if v > 0 else -6, 0), textcoords="offset points",
                ha="left" if v > 0 else "right", va="center", fontsize=11)
ax.axvline(0, color=TEXT2, linewidth=1)
ax.set_xlim(-125, 95)
ax.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75])
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
ax.set_xlabel("change in the odds of cancelling")
ax.grid(axis="x", color=GRID)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
save(fig, "odds")


def perf(y_true, pred):
    return {"accuracy": float(accuracy_score(y_true, pred)), "recall": float(recall_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred)), "f1": float(f1_score(y_true, pred))}


p_tr, p_te = lg1.predict(X_train[cols]), lg1.predict(X_test[cols])
fpr, tpr, thr = roc_curve(y_train, p_tr)
t_roc = float(thr[np.argmax(tpr - fpr)])
N["auc"] = {"train": float(roc_auc_score(y_train, p_tr)), "test": float(roc_auc_score(y_test, p_te))}
N["lr"] = {}
for label, t in [("0.50", 0.5), (f"{t_roc:.2f}", t_roc), ("0.42", 0.42)]:
    N["lr"][label] = {"train": perf(y_train, (p_tr > t).astype(int)), "test": perf(y_test, (p_te > t).astype(int))}
N["t_roc"] = t_roc

# ---------- decision trees, as in the template ----------
Xd = pd.get_dummies(data.drop(columns="booking_status"), drop_first=True, dtype=float)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, y, test_size=0.30, random_state=1)
dt = DecisionTreeClassifier(random_state=1).fit(Xd_tr, yd_tr)
grid = GridSearchCV(DecisionTreeClassifier(random_state=1, class_weight="balanced"),
                    {"max_depth": np.arange(2, 7, 2), "max_leaf_nodes": [50, 75, 150, 250],
                     "min_samples_split": [10, 30, 50, 70]}, scoring=make_scorer(f1_score), cv=5).fit(Xd_tr, yd_tr)
pre = grid.best_estimator_
path = DecisionTreeClassifier(random_state=1, class_weight="balanced").cost_complexity_pruning_path(Xd_tr, yd_tr)
alphas = path.ccp_alphas[:-1]
best, best_f1 = None, -1
for a in alphas:  # the template's own search: every alpha, best test F1
    c = DecisionTreeClassifier(random_state=1, ccp_alpha=a, class_weight="balanced").fit(Xd_tr, yd_tr)
    f = f1_score(yd_te, c.predict(Xd_te))
    if f > best_f1:
        best, best_f1 = c, f
post = best
N["trees"] = {}
for name, mdl in [("unpruned", dt), ("pre-pruned", pre), ("post-pruned", post)]:
    N["trees"][name] = {"train": perf(yd_tr, mdl.predict(Xd_tr)), "test": perf(yd_te, mdl.predict(Xd_te)),
                        "leaves": int(mdl.get_n_leaves()), "depth": int(mdl.get_depth())}
N["pre_params"] = {k: int(v) for k, v in grid.best_params_.items()}
imp = pd.Series(post.feature_importances_, index=Xd.columns).sort_values(ascending=False)
N["post_importance"] = {k: float(v) for k, v in imp.head(8).items()}
imp_pre = pd.Series(pre.feature_importances_, index=Xd.columns).sort_values(ascending=False)
N["pre_importance"] = {k: float(v) for k, v in imp_pre.head(8).items()}
label = {"lead_time": "Lead time", "market_segment_type_Online": "Online segment",
         "no_of_special_requests": "Special requests", "avg_price_per_room": "Room price",
         "arrival_month": "Arrival month", "arrival_date": "Arrival day of month", "arrival_year": "Arrival year",
         "no_of_week_nights": "Week nights", "no_of_weekend_nights": "Weekend nights", "no_of_adults": "Adults",
         "required_car_parking_space": "Parking"}
top = imp.head(7)[::-1]
fig, ax = plt.subplots(figsize=(5.8, 3.8))
ax.barh([label.get(k, k) for k in top.index], top.values, color=[ORANGE if k == "lead_time" else BLUE for k in top.index], height=0.6)
for i, v in enumerate(top.values):
    ax.annotate(f"{v:.0%}", (v, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=11)
ax.set_xlim(0, top.max() * 1.18)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("share of the tree's importance")
ax.grid(axis="x", color=GRID)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
save(fig, "importance")

# key rules of the post-pruned tree: sizable leaves at the extremes
t = post.tree_
parent = {c: (n, "<=") for n, c in enumerate(t.children_left) if c != -1}
parent.update({c: (n, ">") for n, c in enumerate(t.children_right) if c != -1})
leaf = pd.DataFrame({"leaf": post.apply(Xd_tr), "y": yd_tr.values}).groupby("leaf")["y"].agg(["size", "mean"])
leaf = leaf[leaf["size"] >= 300].sort_values("mean", ascending=False)
rules = []
for lf, (n, r) in pd.concat([leaf.head(4), leaf.tail(3)]).iterrows():
    conds, node = [], lf
    while node in parent:
        p, op = parent[node]
        conds.append((Xd.columns[t.feature[p]], op, float(t.threshold[p])))
        node = p
    rules.append({"conditions": conds[::-1], "n": int(n), "rate": float(r)})
N["rules"] = rules

# model comparison chart: test F1
comp = [("LR\n0.50", N["lr"]["0.50"]["test"]["f1"]), (f"LR\n{t_roc:.2f}", N["lr"][f"{t_roc:.2f}"]["test"]["f1"]),
        ("LR\n0.42", N["lr"]["0.42"]["test"]["f1"]), ("Tree\nunpruned", N["trees"]["unpruned"]["test"]["f1"]),
        ("Tree\npre-pruned", N["trees"]["pre-pruned"]["test"]["f1"]),
        ("Tree\npost-pruned", N["trees"]["post-pruned"]["test"]["f1"])]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
b = ax.bar([c[0] for c in comp], [c[1] for c in comp],
           color=[ORANGE if c[0] == "Tree\npost-pruned" else (BLUE if c[0].startswith("Tree") else GRAY) for c in comp], width=0.62)
for bar, (_, v) in zip(b, comp):
    ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=12)
ax.set_ylim(0, 1)
ax.set_ylabel("test F1")
ax.tick_params(axis="x", length=0, labelsize=11)
save(fig, "compare")

# group bookings (appendix)
feats = data.drop(columns="booking_status")
gid = feats.groupby(list(feats.columns), sort=False).ngroup()
cnt = gid.value_counts()
multi = gid.map(cnt) > 1
N["groups"] = {"share_rows": float(multi.mean()),
               "agreement": float(y.groupby(gid).nunique()[cnt[cnt > 1].index].eq(1).mean())}
seen = gid.loc[Xd_te.index].isin(set(gid.loc[Xd_tr.index])).values
pp = post.predict(Xd_te)
N["groups"]["test_seen_share"] = float(seen.mean())
N["groups"]["post_f1_seen"] = float(f1_score(yd_te[seen], pp[seen]))
N["groups"]["post_f1_new"] = float(f1_score(yd_te[~seen], pp[~seen]))
lr_pred = (p_te > t_roc).astype(int).values
N["groups"]["lr_f1_seen"] = float(f1_score(y_test[seen], lr_pred[seen]))
N["groups"]["lr_f1_new"] = float(f1_score(y_test[~seen], lr_pred[~seen]))

# long-lead, higher-price pattern used in the recommendations
mask = (data.lead_time > 151) & (data.avg_price_per_room > 100) & (data.arrival_month <= 11)
N["long_lead_rule"] = {"n": int(mask.sum()), "rate": float(y[mask].mean())}
N["corporate_recall_post"] = float(recall_score(yd_te[(Xd_te["market_segment_type_Corporate"] == 1).values],
                                                pp[(Xd_te["market_segment_type_Corporate"] == 1).values]))

(OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=str))
print(json.dumps({k: N[k] for k in ("lr", "trees", "pre_params", "t_roc", "auc", "lg_dropped", "long_lead_rule",
                                    "corporate_recall_post", "groups")}, indent=1))
