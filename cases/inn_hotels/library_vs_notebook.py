"""Run the recipe library on INN Hotels, following the playbooks, and print what each recipe finds.

Usage: python cases/inn_hotels/library_vs_notebook.py   (from ds-assistant/, with INNHotelsGroup.csv in this folder)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from dsa import load_library  # noqa: E402

warnings.filterwarnings("ignore")
lib = load_library()
R = lib.load
raw = pd.read_csv(HERE / "INNHotelsGroup.csv")
raw["canceled"] = (raw.pop("booking_status") == "Canceled").astype(int)


def show(title, value):
    print(f"\n### {title}\n{value}")


# ---------- Stage 2
show("data_overview", {k: v for k, v in R("data_overview")(raw, id_col="Booking_ID").items()
                       if k in ("rows", "one_row_per_id", "constant_cols", "id_like_cols")})
md = R("missing_and_duplicates")(raw, id_col="Booking_ID")
show("missing_and_duplicates", {k: md[k] for k in md if k != "null_pct"})
show("target_balance", R("target_balance")(raw["canceled"]))
show("domain_rules", R("domain_rules")(raw, {
    "children_over_3": "no_of_children > 3",
    "zero_nights": "no_of_weekend_nights + no_of_week_nights == 0",
    "no_adults": "no_of_adults == 0"}))
lk = R("leakage_scan")(raw.drop(columns=["Booking_ID", "canceled"]), raw["canceled"])
show("leakage_scan (top 5)", lk.head())

# ---------- Stage 4: split and models, the way the playbook routes a yes/no target
split = R("stratified_split")(raw.drop(columns=["Booking_ID", "arrival_year"]), "canceled",
                              val_size=0.2, test_size=0.2, seed=1)


def encode(df):
    X = pd.get_dummies(df.drop(columns="canceled"),
                       columns=["type_of_meal_plan", "room_type_reserved", "market_segment_type"],
                       drop_first=True, dtype=float)
    return X


cols = encode(split["train"]).columns
Xtr, Xva, Xte = (encode(split[k]).reindex(columns=cols, fill_value=0.0) for k in ("train", "val", "test"))
ytr, yva, yte = (split[k]["canceled"] for k in ("train", "val", "test"))
feat_key = lambda df: pd.util.hash_pandas_object(df.drop(columns="canceled"), index=False)
twins = feat_key(split["test"]).isin(set(feat_key(split["train"]))).mean()
show("stratified_split: test rows with an identical twin in train", f"{twins:.1%}")

vif = R("vif_loop")(Xtr, threshold=5)
show("vif_loop dropped", vif["dropped"])
try:
    lr = R("logistic_regression_odds")(Xtr[vif["kept"]], ytr)
    show("logistic_regression_odds: converged?", lr["model"].mle_retvals.get("converged"))
    big_se = lr["model"].bse[lr["model"].bse > 10]
    show("coefficients with standard error > 10 (separation)", big_se)
    show("features with p > 0.05 left in the model", lr["odds"].query("p_value > 0.05").index.tolist())
    p_va = lr["predict_proba"](Xva[vif["kept"]])
except Exception as e:  # noqa: BLE001
    show("logistic_regression_odds FAILED", repr(e))
    p_va = None

if p_va is not None:
    m = R("classification_metrics")(yva, y_prob=p_va)
    show("classification_metrics at 0.5 (val)", {k: round(m[k], 3) for k in ("recall", "precision", "f1", "roc_auc")})
    show("threshold_from_cost", "needs cost_fn and cost_fp; the INN brief gives no costs, so the playbook has no "
                                "recipe to pick a threshold without them")

dt = R("decision_tree_pruned")(Xtr, ytr, Xva, yva, scoring="f1")
chosen = dt["chosen"]
show("decision_tree_pruned", f"chose {dt['chosen_kind']} tree with {chosen.get_n_leaves()} leaves; "
                             f"has rules output: {'rules' in dt}")
from sklearn.metrics import f1_score  # noqa: E402
te_pred = chosen.predict(Xte)
tw = feat_key(split["test"]).isin(set(feat_key(split["train"]))).values
show("decision tree test F1: all / rows with twin in train / unseen rows",
     (round(f1_score(yte, te_pred), 3), round(f1_score(yte[tw], te_pred[tw]), 3),
      round(f1_score(yte[~tw], te_pred[~tw]), 3)))
show("overfit_gap", R("overfit_gap")(chosen, Xtr, ytr, Xva, yva, scoring="f1"))
show("baseline_comparison", R("baseline_comparison")(chosen, Xtr, ytr, Xva, yva, scoring="f1"))
show("feature_importance (top 5)", R("feature_importance")(chosen, Xva, yva, scoring="f1", n_repeats=3).head())
seg = R("segment_performance")(yva.values, chosen.predict(Xva), split["val"]["market_segment_type"].values,
                               metric="recall")
show("segment_performance (recall by segment)", seg)
drift = R("drift_psi")(raw[raw.arrival_year == 2017].drop(columns=["Booking_ID", "canceled"]),
                       raw[raw.arrival_year == 2018].drop(columns=["Booking_ID", "canceled"]))
show("drift_psi 2017 -> 2018 (features only)", drift.head(4))
show("target rate 2017 vs 2018", raw.groupby("arrival_year")["canceled"].mean().round(3).to_dict())


# =====================================================================================
# After the fixes: the same data through the updated playbook route
# =====================================================================================
print("\n\n================ UPDATED ROUTE ================")
md2 = R("missing_and_duplicates")(raw, id_col="Booking_ID")
show("missing_and_duplicates: duplicate_rows_ignoring_id", md2["duplicate_rows_ignoring_id"])
show("domain_rules with date_parts", R("domain_rules")(raw, {}, date_parts={
    "arrival_date_missing_from_calendar": ("arrival_year", "arrival_month", "arrival_date")}))
dg = R("duplicate_groups")(raw, "canceled", id_col="Booking_ID")
show("duplicate_groups", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dg.items() if k != "group_id"})

data = raw.drop(columns=["Booking_ID", "arrival_year"]).assign(gid=dg["group_id"].values)
data["no_of_children"] = data["no_of_children"].clip(upper=3)
sp = R("stratified_split")(data, "canceled", val_size=0.2, test_size=0.2, seed=1, group_col="gid")
show("grouped split: sizes, groups across splits",
     ([len(sp[k]) for k in ("train", "val", "test")], sp["groups_across_splits"]))
enc = lambda df: encode(df.drop(columns="gid"))
cols = enc(sp["train"]).columns
Xtr, Xva, Xte = (enc(sp[k]).reindex(columns=cols, fill_value=0.0) for k in ("train", "val", "test"))
ytr, yva, yte = (sp[k]["canceled"] for k in ("train", "val", "test"))

el = R("logit_pvalue_elimination")(Xtr, ytr)
show("logit_pvalue_elimination: converged, kept, dropped",
     (el["converged"], len(el["kept"]), [(f, r.split(":")[0]) for f, r in el["dropped"]]))
for col in ("lead_time", "avg_price_per_room"):
    lc = R("logit_linearity_check")(Xtr[col], ytr)
    show(f"logit_linearity_check {col}", (round(lc["linear_r2"], 2), lc["monotonic"], lc["suggestion"]))
p_tr, p_va, p_te = (el["predict_proba"](X) for X in (Xtr, Xva, Xte))
th = R("threshold_from_curves")(ytr, p_tr)
show("threshold_from_curves (train)", {k: round(v["t"], 2) for k, v in th.items()})
t = th["best_f1"]["t"]

dt2 = R("decision_tree_pruned")(Xtr, ytr, Xva, yva, scoring="f1")
tree = dt2["chosen"]
show("decision_tree_pruned (grouped validation)",
     f"chose {dt2['chosen_kind']} tree with {tree.get_n_leaves()} leaves")
show("top 3 rules", dt2["rules"].head(3).to_string())

value = (sp["test"]["avg_price_per_room"] * (sp["test"]["no_of_weekend_nights"]
                                             + sp["test"]["no_of_week_nights"]).clip(lower=1)).values
rows = {}
for name, pred in [(f"logistic, threshold {t:.2f}", (p_te >= t).astype(int)),
                   ("decision tree", tree.predict(Xte))]:
    m = R("classification_metrics")(yte, y_pred=pred)
    vc = R("value_capture")(yte, pred, value)
    rows[name] = {"test F1": round(m["f1"], 3), "recall": round(m["recall"], 3),
                  "precision": round(m["precision"], 3), "canceled revenue flagged": round(vc["captured_share"], 3),
                  "good revenue flagged": round(vc["wrongly_flagged_share"], 3)}
show("updated route, test results", pd.DataFrame(rows).T)
seg2 = R("segment_performance")(yte.values, tree.predict(Xte), sp["test"]["market_segment_type"].values,
                                metric="recall")
show("segment_performance after the fix", seg2)
