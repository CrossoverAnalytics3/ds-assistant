import json
import sqlite3

import numpy as np
import pandas as pd
import pytest


# ---------- forecasting ----------

def test_seasonal_naive_forecast(R, monthly_series):
    fc = R("seasonal_naive_forecast")(monthly_series, 6, season_length=12)
    assert list(fc.values) == list(monthly_series.values[-12:-6])
    assert fc.index[0] == pd.Timestamp("2024-01-01")


def test_exponential_smoothing_forecast(R, monthly_series):
    out = R("exponential_smoothing_forecast")(monthly_series.iloc[:-12], 12, season_length=12)
    mae = np.mean(np.abs(out["forecast"].values - monthly_series.values[-12:]))
    assert mae < 15


def test_arima_forecast(R, monthly_series):
    out = R("arima_forecast")(monthly_series, 6, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
    fc = out["forecast"]
    assert (fc["lower"] < fc["mean"]).all() and (fc["mean"] < fc["upper"]).all()
    assert out["adf_p"] > 0.05  # trending series is not stationary


def test_forecast_backtest_beats_naive_on_seasonal_data(R, monthly_series):
    naive = R("seasonal_naive_forecast")
    hw = R("exponential_smoothing_forecast")
    bt = R("forecast_backtest")
    base = bt(monthly_series, lambda s, h: naive(s, h, 1).values, horizon=6, n_folds=4, season_length=12)
    model = bt(monthly_series, lambda s, h: hw(s, h, 12)["forecast"].values, horizon=6, n_folds=4,
               season_length=12)
    assert model["mae"] < base["mae"] and model["mase"] < 1 < base["mase"]


# ---------- validation ----------

def test_classification_metrics(R):
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.1, 0.05]
    out = R("classification_metrics")(y, y_prob=p, threshold=0.5)
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (2, 1, 1, 4)
    assert out["precision"] == pytest.approx(2 / 3) and out["recall"] == pytest.approx(2 / 3)
    assert 0.5 < out["roc_auc"] <= 1


def test_threshold_from_cost(R, clf_split):
    from sklearn.linear_model import LogisticRegression
    Xtr, Xva, ytr, yva = clf_split
    p = LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    pick = R("threshold_from_cost")
    cheap_misses = pick(yva, p, cost_fn=1, cost_fp=1)["best"]["t"]
    costly_misses = pick(yva, p, cost_fn=40, cost_fp=1)["best"]["t"]
    assert costly_misses < cheap_misses


def test_overfit_gap(R, clf_split):
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    Xtr, Xva, ytr, yva = clf_split
    gap = lambda m: R("overfit_gap")(m.fit(Xtr, ytr), Xtr, ytr, Xva, yva, scoring="roc_auc")
    deep = gap(DecisionTreeClassifier(random_state=0))
    simple = gap(LogisticRegression(max_iter=1000))
    assert deep["overfit"] and deep["train"] == pytest.approx(1.0)
    assert deep["gap"] > 3 * simple["gap"]
    assert not R("overfit_gap")(LogisticRegression(max_iter=1000).fit(Xtr, ytr), Xtr, ytr, Xva, yva,
                                scoring="roc_auc", gap_flag=0.1)["overfit"]


def test_cross_validation_stability(R, clf_split):
    from sklearn.linear_model import LogisticRegression
    Xtr, _, ytr, _ = clf_split
    out = R("cross_validation_stability")(LogisticRegression(max_iter=1000), Xtr, ytr, "roc_auc")
    assert len(out["folds"]) == 5 and 0.6 < out["mean"] < 1


def test_regression_error_business(R):
    y = np.array([100, 200, 300, 400])
    p = np.array([110, 190, 330, 400])
    out = R("regression_error_business")(y, p, segments=["a", "a", "b", "b"], tolerance=0.10)
    assert out["mae"] == pytest.approx(12.5) and out["bias"] == pytest.approx(7.5)
    assert out["within_tolerance"] == 1.0
    assert out["by_segment"].index[0] == "b"


def test_calibration_check(R):
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 5000)
    y = (rng.random(5000) < p).astype(int)
    good = R("calibration_check")(y, p)
    bad = R("calibration_check")(y, np.clip(p * 0.4 + 0.5, 0, 1))
    assert not good["needs_recalibration"] and bad["needs_recalibration"]
    assert good["brier"] < good["brier_baseline"]


def test_lift_gains(R):
    rng = np.random.default_rng(0)
    s = rng.random(1000)
    y = (rng.random(1000) < s ** 3).astype(int)
    out = R("lift_gains")(y, s)
    t = out["table"]
    assert t.loc[1, "lift"] > 2 and t["cum_capture"].iloc[-1] == pytest.approx(1.0)
    assert t["n"].sum() == 1000 and 0 < out["ks"] <= 1


def test_feature_importance(R, clf_split):
    from sklearn.ensemble import RandomForestClassifier
    Xtr, Xva, ytr, yva = clf_split
    m = RandomForestClassifier(n_estimators=100, random_state=0).fit(Xtr, ytr)
    out = R("feature_importance")(m, Xva, yva, scoring="roc_auc", n_repeats=5)
    assert out.index[0] == "lead_time" and out.loc["noise", "uncertain"]


def test_segment_performance(R):
    y = np.array([1] * 100 + [1] * 100)
    p = np.array([1] * 90 + [0] * 10 + [1] * 50 + [0] * 50)
    seg = ["north"] * 100 + ["south"] * 100
    out = R("segment_performance")(y, p, seg, metric="recall", gap_flag=0.1)
    assert out.loc["south", "flagged"] and out.loc["north", "flagged"]
    assert out.attrs["overall"] == pytest.approx(0.7)


def test_segment_performance_undefined_recall(R):
    # regression test from INN Hotels: a segment with no positives has no recall
    y = np.array([1, 0, 1, 0] * 20 + [0] * 40)
    p = np.array([1, 0, 0, 0] * 20 + [0] * 40)
    seg = ["online"] * 80 + ["complementary"] * 40
    out = R("segment_performance")(y, p, seg, metric="recall", min_n=10)
    assert np.isnan(out.loc["complementary", "recall"]) and not out.loc["complementary", "flagged"]


def test_cluster_stability(R, blobs):
    X, _ = blobs
    good = R("cluster_stability")(X, k=3, n_boot=8)
    assert good["stable"] and good["ari_mean"] > 0.9
    noise = pd.DataFrame(np.random.default_rng(0).normal(size=(300, 4)))
    assert R("cluster_stability")(noise, k=6, n_boot=8)["ari_mean"] < good["ari_mean"]


def test_drift_psi(R):
    rng = np.random.default_rng(0)
    old = pd.DataFrame({"x": rng.normal(0, 1, 5000), "c": rng.choice(["a", "b"], 5000)})
    same = pd.DataFrame({"x": rng.normal(0, 1, 5000), "c": rng.choice(["a", "b"], 5000)})
    moved = pd.DataFrame({"x": rng.normal(1, 1, 5000), "c": rng.choice(["a", "b"], 5000, p=[0.9, 0.1])})
    assert (R("drift_psi")(old, same)["status"] == "stable").all()
    assert (R("drift_psi")(old, moved)["status"] == "shifted").all()


def test_baseline_comparison(R, clf_split):
    from sklearn.linear_model import LogisticRegression
    Xtr, Xva, ytr, yva = clf_split
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    out = R("baseline_comparison")(m, Xtr, ytr, Xva, yva, scoring="roc_auc")
    assert out.attrs["lift_over_best_baseline"] > 0.1


def test_holdout_final_eval_locks(R, clf_split, tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    Xtr, Xte, ytr, yte = clf_split
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    lock = tmp_path / "test_lock.json"
    ev = R("holdout_final_eval")
    first = ev(m, Xte, yte, {"auc": roc_auc_score}, lock)
    assert first["metrics"]["auc"] > 0.6
    with pytest.raises(RuntimeError):
        ev(m, Xte, yte, {"auc": roc_auc_score}, lock)
    ev(m, Xte, yte, {"auc": roc_auc_score}, lock, force_reason="audit rerun")
    assert len(json.loads(lock.read_text())) == 2


def test_business_impact(R):
    out = R("business_impact")(tp=40, fp=60, fn=10, tn=890, value_tp=500, cost_fp=20,
                               cost_fn=500, scale_to=10000)
    assert out["policies"]["model"] == 40 * 500 - 60 * 20 - 10 * 500
    assert out["policies"]["act_on_nobody"] == -50 * 500
    assert out["best_baseline"] == "act_on_everyone"
    assert out["gain_scaled"] == pytest.approx(out["gain_over_best_baseline"] * 10)


# ---------- text ----------

def test_text_classification_baseline(R):
    rng = np.random.default_rng(0)
    vocab = {"billing": ["invoice", "charge", "refund", "card"],
             "login": ["password", "reset", "locked", "account"],
             "shipping": ["delivery", "late", "package", "tracking"]}
    texts, labels = [], []
    for _ in range(300):
        c = rng.choice(list(vocab))
        texts.append(" ".join(rng.choice(vocab[c], 3)) + " please help")
        labels.append(c)
    out = R("text_classification_baseline")(texts[:200], labels[:200], texts[200:], labels[200:])
    assert out["macro_f1"] > 0.95 and "refund" in out["top_terms"]["billing"] + ["refund"]


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["product", "severity"],
          "properties": {"product": {"type": "string"},
                         "severity": {"type": "string", "enum": ["low", "high"]},
                         "refund": {"type": ["boolean", "null"]}}}


def test_llm_json_extraction_retries_then_succeeds(R, fake_llm):
    llm = fake_llm(['Sure! {"product": "app", "severity": "urgent"}',
                    '{"product": "app", "severity": "high", "refund": null}'])
    out = R("llm_json_extraction")(["app crashed"], SCHEMA, llm, max_retries=2)
    assert out["records"][0]["severity"] == "high" and out["success_rate"] == 1
    assert "must be one of" in llm.prompts[1]


def test_llm_json_extraction_reports_failures(R, fake_llm):
    llm = fake_llm(['{"product": "app", "severity": "low", "extra": 1}'])
    out = R("llm_json_extraction")(["x", "y"], SCHEMA, llm, max_retries=1)
    assert out["success_rate"] == 0 and len(out["failures"]) == 2
    assert "unexpected fields" in out["failures"][0]["error"]
    llm2 = fake_llm(['{"product": 3, "severity": "low"}'])
    assert "should be" in R("llm_json_extraction")(["x"], SCHEMA, llm2, max_retries=0)["failures"][0]["error"]


DOCS = [{"id": "refunds", "text": "Refunds are issued within 14 days of a return being received."},
        {"id": "shipping", "text": "Standard shipping takes 3 to 5 business days."},
        {"id": "warranty", "text": "Phones carry a one year warranty against defects."}]


def test_rag_qa_valid_citation(R, fake_llm):
    llm = fake_llm(["Refunds are issued within 14 days [refunds]."])
    out = R("rag_qa")("How long do refunds take?", DOCS, llm, k=2)
    assert out["answered"] and out["citations_valid"] and out["retrieved"][0][0] == "refunds"
    assert "[refunds]" in llm.prompts[0]


def test_rag_qa_flags_bad_citation_and_not_found(R, fake_llm):
    bad = R("rag_qa")("How long do refunds take?", DOCS, fake_llm(["14 days [policy99]."]), k=1)
    assert not bad["citations_valid"]
    nf = R("rag_qa")("How long do refunds take?", DOCS, fake_llm(["NOT_IN_DOCUMENTS"]))
    assert not nf["answered"]
    none = R("rag_qa")("zebra quantum", DOCS, fake_llm(["x"]))
    assert none["retrieved"] == [] and not none["answered"]


@pytest.fixture
def shop_db():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE orders (id INTEGER, region TEXT, amount REAL)")
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?)",
                     [(1, "north", 10.0), (2, "north", 30.0), (3, "south", 5.0)])
    conn.commit()  # pandas rolls back the connection when a query fails
    return conn


def test_text_to_sql_answers(R, fake_llm, shop_db):
    llm = fake_llm(["```sql\nSELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY total DESC;\n```"])
    out = R("text_to_sql")("Revenue by region?", shop_db, llm)
    assert out["error"] is None and out["result"].iloc[0].tolist() == ["north", 40.0]


def test_text_to_sql_refuses_writes(R, fake_llm, shop_db):
    for bad in ["DROP TABLE orders", "SELECT 1; DELETE FROM orders",
                "WITH x AS (SELECT 1) DELETE FROM orders"]:
        out = R("text_to_sql")("q", shop_db, fake_llm([bad]))
        assert out["result"] is None and out["error"]
    assert shop_db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 3


def test_text_to_sql_retries_on_error(R, fake_llm, shop_db):
    llm = fake_llm(["SELECT nope FROM orders", "SELECT COUNT(*) AS n FROM orders"])
    out = R("text_to_sql")("How many orders?", shop_db, llm, max_retries=1)
    assert out["attempts"] == 2 and out["result"]["n"].iloc[0] == 3


def test_llm_eval_harness(R):
    gold = [{"p": "app", "s": "high"}, {"p": "web", "s": "low"}, {"p": "app", "s": "low"}]
    pred = [{"p": "App ", "s": "high"}, {"p": "web", "s": "high"}, None]
    out = R("llm_eval_harness")(pred, gold, ["p", "s"])
    assert out["field_accuracy"] == {"p": 2 / 3, "s": 1 / 3}
    assert out["exact_match"] == pytest.approx(1 / 3) and out["failure_rate"] == pytest.approx(1 / 3)
