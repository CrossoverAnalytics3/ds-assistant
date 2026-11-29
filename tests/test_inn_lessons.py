"""Tests for the recipes added or changed after running the library on INN Hotels."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def grouped_bookings():
    """Single bookings plus group bookings: identical rows that cancel together."""
    rng = np.random.default_rng(5)
    singles = pd.DataFrame({"lead": rng.integers(0, 300, 1500), "price": rng.normal(100, 20, 1500).round(),
                            "requests": rng.poisson(0.7, 1500)})
    singles["canceled"] = (rng.random(1500) < 1 / (1 + np.exp(-(-1.5 + 0.01 * singles.lead - 0.8 * singles.requests)))).astype(int)
    groups = []
    for g in range(150):
        size = rng.integers(2, 10)
        row = {"lead": rng.integers(0, 300), "price": float(round(rng.normal(100, 20))), "requests": 0,
               "canceled": int(rng.random() < 0.5)}
        groups += [row] * size
    df = pd.concat([singles, pd.DataFrame(groups)], ignore_index=True)
    df.insert(0, "booking_id", np.arange(len(df)))
    return df


def test_duplicate_groups(R, grouped_bookings):
    out = R("duplicate_groups")(grouped_bookings, "canceled", id_col="booking_id")
    assert out["split_by_group"] and out["outcome_agreement"] > 0.9
    assert out["n_groups"] >= 150 and len(out["group_id"]) == len(grouped_bookings)


def test_grouped_split_keeps_groups_together(R, grouped_bookings):
    gid = R("duplicate_groups")(grouped_bookings, "canceled", id_col="booking_id")["group_id"]
    df = grouped_bookings.assign(gid=gid.values)
    out = R("stratified_split")(df, "canceled", val_size=0.2, test_size=0.2, group_col="gid")
    assert out["groups_across_splits"] == 0
    shares = [len(out[k]) / len(df) for k in ("train", "val", "test")]
    assert shares == pytest.approx([0.6, 0.2, 0.2], abs=0.05)
    plain = R("stratified_split")(df, "canceled")
    assert plain["groups_across_splits"] is None


def test_grouped_cv_is_lower_when_groups_share_outcomes(R, grouped_bookings):
    from sklearn.tree import DecisionTreeClassifier
    gid = R("duplicate_groups")(grouped_bookings, "canceled", id_col="booking_id")["group_id"]
    X, y = grouped_bookings[["lead", "price", "requests"]], grouped_bookings["canceled"]
    cvs = R("cross_validation_stability")
    plain = cvs(DecisionTreeClassifier(random_state=0), X, y, "f1")
    grouped = cvs(DecisionTreeClassifier(random_state=0), X, y, "f1", groups=gid)
    assert grouped["mean"] < plain["mean"]
    hs = R("hyperparameter_search")(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 4, None]},
                                    X, y, scoring="f1", search="grid", cv=3, groups=gid)
    assert set(hs["best_params"]) == {"max_depth"}


def test_logit_pvalue_elimination_handles_separation(R):
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({"lead": rng.integers(0, 300, n).astype(float), "noise": rng.normal(size=n),
                      "comp": (rng.random(n) < 0.03).astype(float)})
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 0.01 * X.lead)))).astype(int)
    y[X["comp"] == 1] = 0  # complimentary stays never cancel
    out = R("logit_pvalue_elimination")(X, y)
    reasons = dict(out["dropped"])
    assert reasons["comp"].startswith("separation") and "noise" in reasons
    assert out["kept"] == ["lead"] and out["converged"]
    assert out["predict_proba"](X).shape == (n,)


def test_logit_linearity_check(R):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 300, 20000)
    linear = R("logit_linearity_check")(x, rng.random(20000) < 1 / (1 + np.exp(-(-2 + 0.01 * x))))
    assert linear["linear_r2"] > 0.9 and linear["suggestion"] == "linear is fine"
    peak = R("logit_linearity_check")(x, rng.random(20000) < 1 / (1 + np.exp(-(1 - ((x - 150) / 60) ** 2))))
    assert not peak["monotonic"] and peak["suggestion"].startswith("not monotonic")


def test_threshold_from_curves(R):
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.35 * (y - 0.3) + rng.normal(0, 0.2, 5000), 0, 1)
    out = R("threshold_from_curves")(y, p)
    for k in ("youden", "best_f1", "precision_equals_recall"):
        assert 0 < out[k]["t"] < 1
    pe = out["precision_equals_recall"]
    assert abs(pe["precision"] - pe["recall"]) < 0.02
    assert out["best_f1"]["f1"] >= max(out["youden"]["f1"], pe["f1"]) - 1e-9


def test_value_capture(R):
    out = R("value_capture")([1, 1, 0, 0], [1, 0, 1, 0], [100, 300, 50, 150])
    assert out["value_at_risk"] == 400 and out["captured_share"] == 0.25
    assert out["missed_value"] == 300 and out["wrongly_flagged_share"] == 0.25


def test_decision_tree_rules(R, clf_split):
    Xtr, Xva, ytr, yva = clf_split
    rules = R("decision_tree_pruned")(Xtr, ytr, Xva, yva, scoring="f1")["rules"]
    assert {"rule", "rows", "target_rate"} <= set(rules.columns)
    assert rules["target_rate"].is_monotonic_decreasing and rules["rule"].str.contains("lead_time").any()
