import numpy as np
import pandas as pd
import pytest


# ---------- Stage 2: EDA ----------

def test_data_overview(R, clf_df):
    out = R("data_overview")(clf_df, id_col="booking_id")
    assert out["rows"] == 1500 and out["one_row_per_id"]
    assert "booking_id" not in out["id_like_cols"]
    dup = pd.concat([clf_df, clf_df.head(3)])
    assert not R("data_overview")(dup, id_col="booking_id")["one_row_per_id"]


def test_missing_and_duplicates(R, clf_df):
    df = pd.concat([clf_df, clf_df.head(2)])
    out = R("missing_and_duplicates")(df, id_col="booking_id", flag_pct=0.01)
    assert out["duplicate_rows"] == 2 and out["duplicate_ids"] == 2
    assert out["flagged"] == ["price"]
    copies = pd.concat([clf_df, clf_df.head(5).assign(booking_id=lambda d: d.booking_id + 10_000)])
    out2 = R("missing_and_duplicates")(copies, id_col="booking_id")
    assert out2["duplicate_rows"] == 0 and out2["duplicate_rows_ignoring_id"] == 5


def test_target_balance(R):
    out = R("target_balance")(pd.Series([0] * 90 + [1] * 10), minority_flag=0.2)
    assert out["minority_class"] == 1 and out["imbalanced"] and out["minority_share"] == 0.1
    with pytest.raises(ValueError):
        R("target_balance")(pd.Series([0, 1, None]))


def test_domain_rules(R):
    df = pd.DataFrame({"price": [10, -1, 5], "checkin": pd.to_datetime(["2024-01-02"] * 3),
                       "checkout": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-05"])})
    out = R("domain_rules")(df, {"neg_price": "price < 0", "order": "checkout < checkin"})
    assert out["neg_price"]["violations"] == 1 and out["order"]["example_index"] == [1]
    parts = pd.DataFrame({"y": [2018, 2018, 2020], "m": [2, 3, 2], "d": [29, 1, 29]})
    bad = R("domain_rules")(parts, {}, date_parts={"no_such_date": ("y", "m", "d")})
    assert bad["no_such_date"]["violations"] == 1 and bad["no_such_date"]["example_index"] == [0]


def test_univariate_profile(R, clf_df):
    out = R("univariate_profile")(clf_df, cols=["lead_time", "noise"], skew_flag=1.0)
    assert out.loc["lead_time", "suggest_log"] and not out.loc["noise", "suggest_log"]


def test_bivariate_vs_target(R, clf_df):
    out = R("bivariate_vs_target")(clf_df.drop(columns="booking_id"), "canceled", positive_label=1)
    seg = out["by_category"]["segment"]
    assert seg.index[0] == "online"
    assert list(out["numeric"])[0] == "lead_time"


def test_correlation_matrix(R):
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(0, 0.01, 200), "c": rng.normal(size=200)})
    out = R("correlation_matrix")(df, method="pearson", flag=0.9)
    assert [(p[0], p[1]) for p in out["pairs"]] == [("a", "b")]


def test_group_comparison(R, clf_df):
    out = R("group_comparison")(clf_df, "segment", ["lead_time"], stats=["count", "mean"])
    assert set(out.index) == {"online", "offline", "corporate"}
    assert out[("lead_time", "mean")].is_monotonic_decreasing


def test_tiered_business_metric(R):
    out = R("tiered_business_metric")(pd.Series([3, 10, 25]), [(20, 0.25), (5, 0.15)])
    assert out["per_row"].tolist() == [0.0, 1.5, 6.25]
    assert out["total"] == pytest.approx(7.75)


def test_time_coverage(R):
    d = pd.date_range("2024-01-01", "2024-01-10").delete([3, 4])
    out = R("time_coverage")(pd.DataFrame({"d": d}), "d", freq="D")
    assert out["periods_expected"] == 10 and len(out["missing_periods"]) == 2


def test_leakage_scan(R, clf_df):
    X = clf_df[["lead_time", "noise"]].copy()
    X["refund_amount"] = clf_df["canceled"] * 50.0
    out = R("leakage_scan")(X, clf_df["canceled"])
    assert out.index[0] == "refund_amount" and out.loc["refund_amount", "flagged"]
    assert not out.loc["noise", "flagged"]


def test_leakage_scan_handles_text_columns(R, clf_df):
    # regression test: found on INN Hotels, where text columns crashed the scan
    X = clf_df[["segment", "lead_time"]].copy()
    X["status_note"] = np.where(clf_df["canceled"] == 1, "refund issued", "checked in")
    out = R("leakage_scan")(X, clf_df["canceled"])
    assert out.loc["status_note", "flagged"] and not out.loc["segment", "flagged"]


def test_cohort_retention(R):
    df = pd.DataFrame({"c": [1, 1, 2, 2, 3],
                       "d": ["2024-01-05", "2024-02-03", "2024-01-20", "2024-03-01", "2024-02-11"]})
    out = R("cohort_retention")(df, "c", "d", freq="M")
    assert out["counts"].loc[pd.Period("2024-01", "M"), 0] == 2
    assert out["retention"].loc[pd.Period("2024-01", "M"), 1] == 0.5


def test_rfm_segments(R):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"cust": rng.integers(0, 50, 500),
                       "date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, 500), "D"),
                       "amt": rng.gamma(2, 30, 500)})
    out = R("rfm_segments")(df, "cust", "date", "amt", q=5)
    assert out["R"].between(1, 5).all() and len(out) == df["cust"].nunique()
    best = out["monetary"].idxmax()
    assert out.loc[best, "M"] == 5


# ---------- Stage 3: tests ----------

def test_welch_t_test(R):
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 300), rng.normal(10.8, 3, 300)
    out = R("welch_t_test")(a, b)
    assert out["reject"] and out["ci_low"] < 0.8 < out["ci_high"]
    from scipy import stats
    assert out["p_value"] == pytest.approx(stats.ttest_ind(b, a, equal_var=False).pvalue)


def test_two_proportion_z_test(R):
    out = R("two_proportion_z_test")(100, 1000, 140, 1000)
    assert out["diff"] == pytest.approx(0.04) and out["reject"]
    assert out["ci_low"] < 0.04 < out["ci_high"]


def test_chi_square_independence(R):
    rng = np.random.default_rng(0)
    lang = rng.choice(["en", "es", "fr"], 600)
    conv = np.where(lang == "en", rng.random(600) < 0.5, rng.random(600) < 0.2)
    out = R("chi_square_independence")(pd.DataFrame({"lang": lang, "conv": conv}), "lang", "conv")
    assert out["reject"] and out["expected_ok"] and 0 < out["cramers_v"] < 1


def test_one_way_anova(R):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 100),
                       "v": np.r_[rng.normal(5, 1, 100), rng.normal(5, 1, 100), rng.normal(6, 1, 100)]})
    out = R("one_way_anova")(df, "v", "g")
    assert out["reject"] and len(out["tukey"]) == 3
    ab = out["tukey"][(out["tukey"].group1 == "a") & (out["tukey"].group2 == "b")]
    assert not bool(ab["reject"].iloc[0])


def test_assumption_checks(R):
    rng = np.random.default_rng(0)
    out = R("assumption_checks")({"a": rng.exponential(1, 15), "b": rng.exponential(1, 15)})
    assert out["recommendation"] in ("mann_whitney", "welch_t_test")
    big = R("assumption_checks")({"a": rng.exponential(1, 500), "b": rng.exponential(1, 500)})
    assert big["normal_ok"] and big["recommendation"] == "welch_t_test"


def test_mann_whitney(R):
    rng = np.random.default_rng(0)
    out = R("mann_whitney")(rng.exponential(1, 80), rng.exponential(2, 80))
    assert out["reject"] and out["rank_biserial"] > 0


def test_paired_t_test(R):
    rng = np.random.default_rng(0)
    before = rng.normal(50, 10, 60)
    after = before + rng.normal(2, 1, 60)
    out = R("paired_t_test")(before, after)
    assert out["reject"] and out["ci_low"] < 2 < out["ci_high"]


def test_bootstrap_ci(R):
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 400), rng.normal(0.5, 1, 400)
    out = R("bootstrap_ci")(a, b, stat="median", n_boot=500)
    assert out["ci_low"] > 0
    one = R("bootstrap_ci")(a, n_boot=500)
    assert one["ci_low"] < 0 < one["ci_high"]


def test_power_sample_size(R):
    out = R("power_sample_size")(0.10, 0.10, relative=True)
    # textbook figure for 10% -> 11% at 80% power, alpha 0.05 is roughly 14,700 per group
    assert 14000 < out["n_per_group_a"] < 15500
    with pytest.raises(ValueError):
        R("power_sample_size")(0.95, 0.10)


def test_multiple_testing_correction(R):
    out = R("multiple_testing_correction")({"h1": 0.001, "h2": 0.03, "h3": 0.04}, method="holm")
    assert out.loc["h1", "reject"] and not out.loc["h3", "reject"]


def test_ab_test_readout(R):
    ok = R("ab_test_readout")(500, 10000, 600, 10000)
    assert ok["srm_ok"] and ok["decision"].startswith("B wins")
    broken = R("ab_test_readout")(500, 10000, 600, 11000)
    assert not broken["srm_ok"] and broken["decision"].startswith("stop")
