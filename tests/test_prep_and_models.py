import numpy as np
import pandas as pd
import pytest


# ---------- Stage 4: prep ----------

def test_stratified_split(R, clf_df):
    out = R("stratified_split")(clf_df, "canceled", val_size=0.2, test_size=0.2)
    sizes = [len(out[k]) for k in ("train", "val", "test")]
    assert sum(sizes) == len(clf_df) and sizes == [900, 300, 300]
    rates = [out["target_shares"][k][1] for k in ("train", "val", "test")]
    assert max(rates) - min(rates) < 0.01
    ids = [set(out[k]["booking_id"]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_time_based_split(R):
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=100)})
    out = R("time_based_split")(df, "d", "2024-03-01", "2024-03-21")
    assert out["train"]["d"].max() < out["val"]["d"].min() <= out["val"]["d"].max() < out["test"]["d"].min()
    with pytest.raises(ValueError):
        R("time_based_split")(df, "d", "2024-03-21", "2024-03-01")


def test_fix_impossible_values(R):
    df = pd.DataFrame({"a": [-1, 5, 200], "b": [1, 2, 3]})
    out = R("fix_impossible_values")(df, {"a": {"min": 0, "max": 100, "action": "nan"},
                                         "b": {"max": 2, "action": "clip"}})
    assert out["df"]["a"].isna().sum() == 2 and out["df"]["b"].tolist() == [1, 2, 2]
    assert df["a"].tolist() == [-1, 5, 200]  # input untouched


def test_group_median_impute(R):
    train = pd.DataFrame({"brand": ["x", "x", "y", "y"], "os": ["a", "a", "a", "b"],
                          "screen": [10.0, 12.0, 20.0, np.nan]})
    val = pd.DataFrame({"brand": ["x", "z"], "os": ["b", "a"], "screen": [np.nan, np.nan]})
    out = R("group_median_impute")(train, [val], "screen", ["brand", "os"])
    assert out["others"][0]["screen"].tolist() == [11.0, 12.0]  # brand fallback, then overall
    assert out["train"]["screen"].iloc[3] == 20.0


def test_log_transform(R):
    out = R("log_transform")(pd.DataFrame({"a": [0, np.e - 1]}), ["a"])
    assert out["a_log"].tolist() == pytest.approx([0, 1])
    with pytest.raises(ValueError):
        R("log_transform")(pd.DataFrame({"a": [-1]}), ["a"])


def test_outlier_capping(R):
    train = pd.DataFrame({"a": list(range(1, 21)) + [1000]})
    test = pd.DataFrame({"a": [5000]})
    out = R("outlier_capping")(train, [test], ["a"])
    hi = out["fences"]["a"][1]
    assert out["train"]["a"].max() == hi and out["others"][0]["a"].iloc[0] == hi
    assert out["capped"]["a"] == 1


def test_build_preprocessor(R, clf_df):
    pre = R("build_preprocessor")(["lead_time", "price"], ["segment"], scale=True)
    Xt = pre.fit_transform(clf_df)
    assert Xt.shape == (1500, 5) and not np.isnan(Xt).any()
    new = clf_df.head(2).assign(segment="never_seen")
    assert pre.transform(new).shape == (2, 5)


def test_target_encode(R):
    rng = np.random.default_rng(0)
    zips = rng.choice([f"z{i}" for i in range(200)], 2000)
    rate = {z: rng.random() for z in set(zips)}
    y = (rng.random(2000) < np.array([rate[z] for z in zips])).astype(int)
    X = pd.DataFrame({"zip": zips, "other": rng.normal(size=2000)})
    out = R("target_encode")(X.iloc[:1500], y[:1500], [X.iloc[1500:]], ["zip"])
    assert list(out["train"].columns) == ["other", "zip_te"]
    assert out["others"][0]["zip_te"].between(0, 1).all()


def test_date_features(R):
    df = pd.DataFrame({"arrival": ["2024-06-15"], "booked": ["2024-06-01"]})
    out = R("date_features")(df, "arrival", reference_col="booked")
    assert out["arrival_is_weekend"].iloc[0] == 1 and out["days_booked_to_arrival"].iloc[0] == 14
    assert "arrival" not in out


def test_vif_loop(R):
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    X = pd.DataFrame({"a": a, "a_copy": a + rng.normal(0, 0.05, 300), "b": rng.normal(size=300)})
    out = R("vif_loop")(X, threshold=5)
    assert len(out["dropped"]) == 1 and "b" in out["kept"]
    kept = R("vif_loop")(X, threshold=5, keep=["a"])
    assert kept["dropped"][0][0] == "a_copy"


def test_resample_in_pipeline(R, clf_split):
    from sklearn.linear_model import LogisticRegression
    Xtr, Xte, ytr, yte = clf_split
    pipe = R("resample_in_pipeline")(None, LogisticRegression(max_iter=1000), method="smote")
    pipe.fit(Xtr, ytr)
    assert pipe.predict_proba(Xte).shape == (len(Xte), 2)
    with pytest.raises(ValueError):
        R("resample_in_pipeline")(None, LogisticRegression(), method="bogus")


# ---------- Stage 4: models ----------

def test_linear_regression_ols(R, reg_data):
    Xtr, ytr, Xva, yva = reg_data
    out = R("linear_regression_ols")(Xtr, ytr, Xva, yva)
    assert out["coefs"].loc["screen", "ci_low"] < 6 < out["coefs"].loc["screen", "ci_high"]
    assert out["checks"]["equal_variance_ok"] and out["checks"]["independence_ok"]
    assert out["val"]["rmse"] < 7


def test_regularized_regression(R, reg_data):
    Xtr, ytr, _, _ = reg_data
    X = Xtr.assign(junk=np.random.default_rng(0).normal(size=len(Xtr)))
    out = R("regularized_regression")(X, ytr, kind="lasso")
    # per-SD effects: ram 4 x ~5.1, screen 6 x 3, age -0.05 x ~260, junk 0
    assert list(out["coefs"].index[:3]) == ["ram", "screen", "age_days"]
    assert abs(out["coefs"]["junk"]) < 0.5
    for kind in ("ridge", "elasticnet"):
        assert R("regularized_regression")(X, ytr, kind=kind)["alpha"] > 0


def test_logistic_regression_odds(R, clf_split):
    Xtr, Xte, ytr, yte = clf_split
    out = R("logistic_regression_odds")(Xtr, ytr)
    assert out["odds"].loc["lead_time", "odds_ratio"] > 1
    assert out["odds"].loc["requests", "odds_ratio"] < 1
    p = out["predict_proba"](Xte)
    assert p.shape == (len(Xte),) and ((p >= 0) & (p <= 1)).all()


def test_decision_tree_pruned(R, clf_split):
    Xtr, Xte, ytr, yte = clf_split
    out = R("decision_tree_pruned")(Xtr, ytr, Xte, yte, scoring="f1")
    t = out["table"]
    full = t[t.kind == "full"].iloc[0]
    assert full["train"] > full["val"]
    assert out["chosen"].get_n_leaves() < out["full"].get_n_leaves()


def test_tree_ensembles_compare(R, clf_split, reg_data):
    Xtr, Xte, ytr, yte = clf_split
    out = R("tree_ensembles_compare")(Xtr, ytr, Xte, yte, scoring="roc_auc")
    assert {"random_forest", "gradient_boosting", "adaboost", "bagging"} <= set(out["table"].index)
    assert (out["table"]["val"] > 0.6).all()
    rX, ry, rXv, ryv = reg_data
    reg = R("tree_ensembles_compare")(rX, ry, rXv, ryv, task="regression")
    assert reg["scoring"] == "neg_root_mean_squared_error"


def test_hyperparameter_search(R, clf_split):
    from sklearn.ensemble import RandomForestClassifier
    Xtr, _, ytr, _ = clf_split
    out = R("hyperparameter_search")(RandomForestClassifier(n_estimators=50, random_state=0),
                                     {"max_depth": [2, 4, 8], "min_samples_leaf": [5, 20]},
                                     Xtr, ytr, scoring="roc_auc", search="grid", cv=3)
    assert len(out["top"]) == 5 and out["best_cv_std"] >= 0
    assert set(out["best_params"]) == {"max_depth", "min_samples_leaf"}


def test_stacking_ensemble(R, clf_split):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    Xtr, Xte, ytr, yte = clf_split
    m = R("stacking_ensemble")([("rf", RandomForestClassifier(n_estimators=50, random_state=0)),
                                ("lr", LogisticRegression(max_iter=1000))], Xtr, ytr, cv=3)
    assert m.predict_proba(Xte).shape == (len(Xte), 2)


def test_poisson_regression(R):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.uniform(20, 70, 800)})
    expo = rng.uniform(0.5, 2, 800)
    y = rng.poisson(expo * np.exp(-2 + 0.02 * X["age"]))
    out = R("poisson_regression")(X, y, exposure=expo)
    assert out["rate_ratios"].loc["age", "ci_low"] < np.exp(0.02) < out["rate_ratios"].loc["age", "ci_high"]
    assert not out["overdispersed"]


def test_kmeans_clustering(R, blobs):
    X, _ = blobs
    out = R("kmeans_clustering")(X, k_range=range(2, 7))
    assert out["best_k"] == 3 and len(out["labels"]) == len(X)


def test_hierarchical_clustering(R, blobs):
    from sklearn.metrics import adjusted_rand_score
    X, truth = blobs
    out = R("hierarchical_clustering")(X, methods=("ward", "average"), k=3)
    assert 0 < out["table"]["cophenetic"].max() <= 1
    assert adjusted_rand_score(truth, out["labels"]) > 0.9


def test_cluster_profiles(R, blobs):
    X, truth = blobs
    out = R("cluster_profiles")(X, truth)
    assert out["sizes"]["n"].sum() == len(X) and len(out["distinctive"][0]) == 3


def test_pca_reduce(R):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 2))
    X = pd.DataFrame(np.c_[base, base @ rng.normal(size=(2, 4)) + rng.normal(0, 0.01, (300, 4))])
    X.columns = [f"f{i}" for i in range(6)]
    out = R("pca_reduce")(X, variance_target=0.99)
    assert out["n_components"] == 2 and out["loadings"].shape == (6, 2)


def test_anomaly_detection(R):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (500, 3)), rng.normal(8, 1, (5, 3))]
    out = R("anomaly_detection")(X, contamination=0.01)
    assert set(np.argsort(out["scores"])[-5:]) == set(range(500, 505))


def test_survival_curves(R):
    rng = np.random.default_rng(0)
    g = np.repeat(["monthly", "annual"], 300)
    t_true = np.where(g == "monthly", rng.exponential(100, 600), rng.exponential(400, 600))
    cens = rng.uniform(0, 500, 600)
    dur, ev = np.minimum(t_true, cens), (t_true <= cens).astype(int)
    out = R("survival_curves")(dur, ev, groups=g, at_times=(90,))
    assert out["at_times"]["annual"][90] > out["at_times"]["monthly"][90]
    assert out["logrank_p"] < 0.001
    # exponential(100): true median is 100 * ln 2, about 69 days
    assert 55 < out["median"]["monthly"] < 85


def test_cox_ph(R):
    rng = np.random.default_rng(0)
    n = 800
    monthly = rng.integers(0, 2, n)
    t_true = rng.exponential(1 / (0.01 * np.exp(np.log(2) * monthly)))
    cens = rng.uniform(0, 300, n)
    df = pd.DataFrame({"t": np.minimum(t_true, cens), "e": (t_true <= cens).astype(int),
                       "monthly": monthly, "noise": rng.normal(size=n)})
    out = R("cox_ph")(df, "t", "e", ["monthly", "noise"])
    hr = out["hazards"].loc["monthly"]
    assert hr["ci_low"] < 2 < hr["ci_high"]
    assert out["ph_check"]["monthly"]["ok"]
    # break proportional hazards: monthly churn is front-loaded, annual churn builds up
    tt = np.where(monthly == 1, 100 * rng.weibull(0.5, n), 100 * rng.weibull(1.5, n))
    broken = df.assign(t=np.minimum(tt, cens), e=(tt <= cens).astype(int))
    assert not R("cox_ph")(broken, "t", "e", ["monthly", "noise"])["ph_check"]["monthly"]["ok"]


def test_market_basket_pairs(R):
    rows = []
    for o in range(200):
        rows.append((o, "bread"))
        if o % 2 == 0:
            rows += [(o, "chips"), (o, "salsa")]
    for o in range(200, 300):
        rows.append((o, "milk"))
    df = pd.DataFrame(rows, columns=["order", "item"])
    out = R("market_basket_pairs")(df, "order", "item", min_support=0.05)
    top = out.iloc[0]
    assert {top.antecedent, top.consequent} == {"chips", "salsa"} and top.lift == pytest.approx(3.0)
    assert top.confidence == pytest.approx(1.0)
