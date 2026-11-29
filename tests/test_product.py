"""Product analytics track (stages 6 to 9): every recipe on data with a known answer,
and the SQL versions run in SQLite against the Python versions."""
import sqlite3

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def activity():
    """120 days of activity: users join over the first 60 days and fade out."""
    rng = np.random.default_rng(11)
    rows = []
    start = pd.Timestamp("2024-01-01")
    for u in range(600):
        d0 = int(rng.integers(0, 60))
        p = rng.uniform(0.05, 0.6)
        for d in range(d0, 120):
            if d == d0 or rng.random() < p * np.exp(-(d - d0) / 40):
                rows.append((u, start + pd.Timedelta(days=d, hours=int(rng.integers(0, 23)))))
    return pd.DataFrame(rows, columns=["user_id", "ts"])


def sqlite_with(df, name="events"):
    conn = sqlite3.connect(":memory:")
    out = df.copy()
    out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_sql(name, conn, index=False)
    return conn


# ---------- Stage 6

def test_engagement_metrics_matches_sql_and_brute_force(R, lib, activity):
    out = R("engagement_metrics")(activity, "user_id", "ts")
    day = pd.Timestamp("2024-02-15")
    days = activity["ts"].dt.normalize()
    assert out.loc[day, "mau"] == activity.loc[(days > day - pd.Timedelta(days=28)) & (days <= day), "user_id"].nunique()
    assert out.loc[day, "wau"] == activity.loc[(days > day - pd.Timedelta(days=7)) & (days <= day), "user_id"].nunique()
    assert out["mau"].iloc[:27].isna().all() and out["stickiness"].iloc[27:].between(0, 1).all()
    sql = pd.read_sql_query(lib.get("engagement_metrics").sql, sqlite_with(activity))
    sql["day"] = pd.to_datetime(sql["day"])
    merged = out.iloc[27:].reset_index().merge(sql, on="day", suffixes=("", "_sql"))
    assert len(merged) == len(out) - 27
    for c in ("dau", "wau", "mau"):
        assert (merged[c] == merged[f"{c}_sql"]).all(), c


@pytest.fixture(scope="module")
def funnel_events():
    rng = np.random.default_rng(3)
    rows, t0 = [], pd.Timestamp("2024-03-01")
    for u in range(2000):
        t = t0 + pd.Timedelta(minutes=int(rng.integers(0, 10000)))
        seg = "mobile" if u % 2 else "desktop"
        rows.append((u, "view", t, seg))
        if rng.random() < (0.5 if seg == "desktop" else 0.3):
            t = t + pd.Timedelta(minutes=int(rng.integers(1, 3000)))
            rows.append((u, "cart", t, seg))
            if rng.random() < 0.6:
                rows.append((u, "purchase", t + pd.Timedelta(minutes=int(rng.integers(1, 3000))), seg))
    # out of order: purchase logged before any view must not count
    rows.append((9999, "purchase", t0, "desktop"))
    rows.append((9999, "cart", t0, "desktop"))
    rows.append((9999, "view", t0 + pd.Timedelta(hours=1), "desktop"))
    return pd.DataFrame(rows, columns=["user_id", "step", "ts", "segment"])


def test_funnel_conversion_matches_sql(R, lib, funnel_events):
    steps = ["view", "cart", "purchase"]
    out = R("funnel_conversion")(funnel_events, "user_id", "step", "ts", steps)
    assert out["users"].is_monotonic_decreasing and out["from_start"].iloc[0] == 1.0
    sql = pd.read_sql_query(lib.get("funnel_conversion").sql, sqlite_with(funnel_events)).iloc[0]
    assert list(out["users"]) == [sql["step_1"], sql["step_2"], sql["step_3"]]
    by_seg = R("funnel_conversion")(funnel_events, "user_id", "step", "ts", steps, segment_col="segment")
    assert by_seg.loc[("desktop", 1), "from_previous"] > by_seg.loc[("mobile", 1), "from_previous"]
    short = R("funnel_conversion")(funnel_events, "user_id", "step", "ts", steps, window_hours=6)
    assert (short["users"] <= out["users"]).all() and short["users"].iloc[2] < out["users"].iloc[2]


def test_retention_curve_known_answer_and_sql(R, lib, activity):
    t = pd.Timestamp("2024-01-01")
    tiny = pd.DataFrame({"user_id": [1, 1, 2, 2, 3, 4],
                         "ts": [t, t + pd.Timedelta(days=1), t, t + pd.Timedelta(days=3), t, t + pd.Timedelta(days=9)]})
    out = R("retention_curve")(tiny, "user_id", "ts", days=(1, 7))
    # day 1: users 1, 2, 3 eligible (user 4 starts on the last day); only user 1 came back on day 1
    assert out.loc[1, "eligible"] == 3 and out.loc[1, "retained"] == 1
    unb = R("retention_curve")(tiny, "user_id", "ts", days=(1,), kind="unbounded")
    assert unb.loc[1, "retained"] == 2
    full = R("retention_curve")(activity, "user_id", "ts", days=(7,))
    sql = pd.read_sql_query(lib.get("retention_curve").sql, sqlite_with(activity)).iloc[0]
    assert full.loc[7, "eligible"] == sql["eligible"] and full.loc[7, "retained"] == sql["retained"]
    assert full.loc[7, "ci_low"] < full.loc[7, "rate"] < full.loc[7, "ci_high"]


def test_goal_from_forecast_ets(R):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=180, freq="D")
    y = 1000 + 2 * np.arange(180) + 80 * (idx.dayofweek >= 5) + rng.normal(0, 20, 180)
    out = R("goal_from_forecast")(pd.Series(y, index=idx), horizon=30, target_lift=0.05, n_sims=300)
    assert out["method"] == "ets" and out["warning"] is None
    assert out["baseline_p10"] < out["baseline_p50"] < out["baseline_p90"]
    assert out["target"] == pytest.approx(out["baseline_p50"] * 1.05)
    assert out["prob_baseline_reaches_target"] < 0.05
    easy = R("goal_from_forecast")(pd.Series(y, index=idx), horizon=30, target_lift=0.0, n_sims=300)
    assert 0.4 < easy["prob_baseline_reaches_target"] < 0.6


def test_goal_from_forecast_yoy_sees_the_yearly_peak(R):
    # regression test from Online Retail II: a big Q4 peak that a weekly-pattern model can't see
    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-01", "2024-08-31", freq="D")
    doy = idx.dayofyear.to_numpy()
    years = (idx.year - 2022).to_numpy()
    level = 1000 * 1.10 ** years * (1 + 1.5 * np.exp(-((doy - 320) / 25) ** 2))
    y = pd.Series(level * rng.lognormal(0, 0.05, len(idx)), index=idx)
    future = pd.date_range("2024-09-01", periods=91, freq="D")
    actual = (1000 * 1.10 ** 2 * (1 + 1.5 * np.exp(-((future.dayofyear.to_numpy() - 320) / 25) ** 2))).sum()
    yoy = R("goal_from_forecast")(y, horizon=91, n_sims=500)
    assert yoy["method"] == "yoy"
    assert yoy["baseline_p10"] < actual < yoy["baseline_p90"]
    assert yoy["baseline_p50"] == pytest.approx(actual, rel=0.05)
    with pytest.warns(UserWarning, match="negative totals"):
        ets = R("goal_from_forecast")(y, horizon=91, n_sims=300, method="ets")
    assert ets["baseline_p50"] < 0.85 * actual and ets["warning"]


# ---------- Stage 7

def test_power_continuous_round_trip_and_statsmodels(R):
    from statsmodels.stats.power import NormalIndPower
    out = R("power_continuous")(std=10.0, mde=0.5)
    sm_n = NormalIndPower().solve_power(effect_size=0.05, alpha=0.05, power=0.8)
    assert out["n_per_group"] == pytest.approx(sm_n, rel=0.01)
    back = R("power_continuous")(std=10.0, n_per_group=out["n_per_group"])
    assert back["mde"] == pytest.approx(0.5, rel=0.01)
    cuped = R("power_continuous")(std=10.0, mde=0.5, variance_reduction=0.5)
    assert cuped["n_per_group"] == pytest.approx(out["n_per_group"] / 2, rel=0.01)
    with pytest.raises(ValueError):
        R("power_continuous")(std=1.0)


def test_ratio_metric_delta_matches_bootstrap(R):
    rng = np.random.default_rng(1)

    def users(n, lift):
        sessions = rng.poisson(5, n) + 1
        ctr = np.clip(rng.beta(2, 8, n) * (1 + lift), 0, 1)  # users differ a lot in click-through
        return rng.binomial(sessions, ctr), sessions

    ca, sa = users(4000, 0.0)
    cb, sb = users(4000, 0.10)
    out = R("ratio_metric_delta")(ca, sa, cb, sb)
    boots = []
    for _ in range(300):
        i, j = rng.integers(0, 4000, 4000), rng.integers(0, 4000, 4000)
        boots.append(cb[j].sum() / sb[j].sum() - ca[i].sum() / sa[i].sum())
    assert out["se_delta"] == pytest.approx(np.std(boots), rel=0.15)
    assert out["se_naive"] < out["se_delta"]  # sessions aren't independent
    assert out["ci_low"] < out["diff"] < out["ci_high"] and out["relative_lift"] > 0


def test_cuped_adjustment(R):
    rng = np.random.default_rng(2)
    n = 20000
    xa, xb = rng.gamma(2, 10, n), rng.gamma(2, 10, n)
    ya = xa + rng.normal(0, 10, n)
    yb = xb + rng.normal(0, 10, n) + 1.0
    out = R("cuped_adjustment")(ya, xa, yb, xb)
    assert out["ci_low"] < 1.0 < out["ci_high"]
    assert out["se_adjusted"] < 0.8 * out["se_unadjusted"]
    corr2 = np.corrcoef(np.r_[xa, xb], np.r_[ya, yb])[0, 1] ** 2
    assert out["variance_reduction"] == pytest.approx(corr2, abs=0.02)


def test_sequential_boundaries_match_published_values(R):
    obf = R("sequential_boundaries")(5, kind="obrien_fleming")
    assert obf["boundaries"][-1] == pytest.approx(2.040, abs=0.03)
    assert obf["boundaries"][0] == pytest.approx(4.562, abs=0.07)
    poc = R("sequential_boundaries")(5, kind="pocock")
    assert poc["boundaries"][0] == pytest.approx(2.413, abs=0.03)
    assert obf["naive_alpha"] == pytest.approx(0.142, abs=0.01)


def test_novelty_check(R):
    rng = np.random.default_rng(4)
    rows = []
    for day in range(21):
        lift = 0.20 * np.exp(-day / 4)
        for g, mult in [("A", 1.0), ("B", 1 + lift)]:
            for v in rng.normal(10 * mult, 2, 400):
                rows.append((day, g, v))
    df = pd.DataFrame(rows, columns=["day", "group", "minutes"])
    out = R("novelty_check")(df, "day", "group", "minutes", "A", "B")
    assert out["wearing_off"] and out["early_lift"] > 0.05 > out["late_lift"]
    steady = df.copy()
    steady.loc[steady.group == "B", "minutes"] = rng.normal(11, 2, (steady.group == "B").sum())
    assert not R("novelty_check")(steady, "day", "group", "minutes", "A", "B")["wearing_off"]


def test_heterogeneous_effects(R):
    rng = np.random.default_rng(5)
    n = 8000
    seg = rng.choice(["new", "existing"], n)
    grp = rng.choice(["A", "B"], n)
    y = rng.normal(10, 3, n) + np.where((grp == "B") & (seg == "new"), 1.0, 0.0)
    out = R("heterogeneous_effects")(pd.DataFrame({"g": grp, "s": seg, "y": y}), "g", "y", "s", "A", "B")
    assert out["interaction_p"] < 0.001
    assert out["table"].loc["new", "p_holm"] < 0.05 < out["table"].loc["existing", "p_holm"]
    flat = rng.normal(10, 3, n) + np.where(grp == "B", 0.3, 0.0)
    out2 = R("heterogeneous_effects")(pd.DataFrame({"g": grp, "s": seg, "y": flat}), "g", "y", "s", "A", "B")
    assert out2["interaction_p"] > 0.05


def test_cluster_randomized_readout(R):
    rng = np.random.default_rng(6)
    rows = []
    for c in range(80):
        arm = "B" if c % 2 else "A"
        cluster_effect = rng.normal(0, 1.0)  # sd 1 between clusters, 2 within -> ICC 0.2
        for v in rng.normal(10 + cluster_effect + (0.5 if arm == "B" else 0), 2.0, 100):
            rows.append((c, arm, v))
    out = R("cluster_randomized_readout")(pd.DataFrame(rows, columns=["c", "g", "y"]), "c", "g", "y", "A", "B")
    assert out["icc"] == pytest.approx(0.2, abs=0.08)
    assert out["se_cluster"] > 3 * out["se_naive"]
    assert out["design_effect"] == pytest.approx(1 + 99 * out["icc"])
    assert out["n_clusters"] == 80


def test_experiment_scorecard_decisions(R):
    rng = np.random.default_rng(7)
    n = 20000
    base = lambda m, s: rng.normal(m, s, n)
    primary_up = {"a": base(10, 5), "b": base(10.3, 5), "role": "primary", "good": "up"}
    safe_latency = {"a": base(200, 20), "b": base(200, 20), "role": "guardrail", "good": "down", "margin": 0.01}
    bad_latency = {"a": base(200, 20), "b": base(212, 20), "role": "guardrail", "good": "down", "margin": 0.01}
    noisy_guard = {"a": rng.normal(1, 50, 200), "b": rng.normal(1, 50, 200), "role": "guardrail", "good": "up",
                   "margin": 0.01}
    sc = R("experiment_scorecard")
    ok = sc({"revenue": primary_up, "latency": safe_latency}, n, n)
    assert ok["decision"] == "ship" and ok["table"].loc["latency", "status"] == "pass"
    harm = sc({"revenue": primary_up, "latency": bad_latency}, n, n)
    assert harm["decision"].startswith("don't ship") and harm["table"].loc["latency", "status"] == "breached"
    noisy = sc({"revenue": primary_up, "complaints": noisy_guard}, n, n)
    assert noisy["table"].loc["complaints", "status"] == "unproven" and "caution" in noisy["decision"]
    assert sc({"revenue": primary_up}, n, int(n * 1.05))["decision"].startswith("stop")


# ---------- Stage 8

def make_panel(effect, pretrend=0.0, seed=8):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(40):
        treated = int(u < 20)
        level = rng.normal(100, 10)
        for t in range(12):
            post = int(t >= 8)
            y = level + 2 * t + pretrend * treated * t + effect * treated * post + rng.normal(0, 2)
            rows.append((u, t, treated, post, y))
    return pd.DataFrame(rows, columns=["unit", "t", "treated", "post", "y"])


def test_diff_in_diff(R):
    out = R("diff_in_diff")(make_panel(5.0), "unit", "t", "treated", "post", "y")
    assert out["ci_low"] < 5.0 < out["ci_high"] and out["pretrend_p"] > 0.05
    bad = R("diff_in_diff")(make_panel(5.0, pretrend=1.0), "unit", "t", "treated", "post", "y")
    assert bad["pretrend_p"] < 0.01


def test_synthetic_control(R):
    rng = np.random.default_rng(9)
    T = 40
    t = np.arange(T)
    donors = {f"d{i}": 100 + rng.normal(0, 1) * t + 10 * np.sin(t / (3 + i)) + rng.normal(0, 0.5, T) for i in range(10)}
    panel = pd.DataFrame(donors, index=t)
    panel["treated"] = 0.6 * panel["d0"] + 0.4 * panel["d3"] + np.where(t >= 30, 15.0, 0.0)
    out = R("synthetic_control")(panel, "treated", 30)
    assert out["weights"].index[:2].tolist() in (["d0", "d3"], ["d3", "d0"])
    assert out["effect_post"] == pytest.approx(15.0, abs=2.0)
    assert out["placebo_p"] <= 1 / 11 + 1e-9


def test_propensity_matching(R):
    rng = np.random.default_rng(10)
    n = 6000
    engagement = rng.normal(0, 1, n)
    tenure = rng.normal(0, 1, n)
    opted = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * engagement + 0.5 * tenure)))).astype(int)
    spend = 20 + 6 * engagement + 2 * tenure + 2.0 * opted + rng.normal(0, 2, n)
    df = pd.DataFrame({"opted": opted, "spend": spend, "engagement": engagement, "tenure": tenure})
    out = R("propensity_matching")(df, "opted", "spend", ["engagement", "tenure"])
    assert out["naive_diff"] > 6
    assert out["ci_low"] < 2.0 < out["ci_high"]
    assert (out["balance"]["smd_after"].abs() < 0.1).all() and (out["balance"]["smd_before"].abs() > 0.3).any()


# ---------- Stage 9

def test_metric_anomaly_flag(R):
    idx = pd.date_range("2024-01-01", periods=70, freq="D")
    rng = np.random.default_rng(12)
    y = pd.Series(1000 + 200 * (idx.dayofweek >= 5) + rng.normal(0, 15, 70), index=idx)
    y.iloc[60] *= 0.7
    out = R("metric_anomaly_flag")(y)
    assert out["flagged"].sum() == 1 and out.index[out["flagged"]][0] == idx[60]
    assert out["expected"].iloc[:28].isna().all()


def test_metric_drop_drilldown(R):
    df = pd.DataFrame({"period": ["w1"] * 3 + ["w2"] * 3, "country": ["UK", "FR", "DE"] * 2,
                       "platform": ["ios", "web", "web"] * 2, "revenue": [100, 50, 50, 60, 52, 48]})
    out = R("metric_drop_drilldown")(df, "period", "w1", "w2", "revenue", ["country", "platform"])
    assert out["total_change"] == -40
    assert out["country"].index[0] == "UK" and out["country"].loc["UK", "share_of_change"] == pytest.approx(1.0)
    assert out["platform"].loc["web", "change"] == 0


def test_mix_rate_decomposition_simpsons(R):
    # both segments convert better in w2, but traffic shifts to the low-converting segment
    df = pd.DataFrame({"period": ["w1", "w1", "w2", "w2"], "seg": ["desktop", "mobile"] * 2,
                       "conv": [100, 20, 55, 60], "visits": [1000, 1000, 500, 2500]})
    out = R("mix_rate_decomposition")(df, "period", "w1", "w2", "seg", "conv", "visits")
    assert out["simpsons"] and out["total_change"] < 0 and out["rate_effect"] > 0 and out["mix_effect"] < 0
    assert out["mix_effect"] + out["rate_effect"] + out["interaction"] == pytest.approx(out["total_change"])


def test_metric_tree_decomposition(R):
    base = {"customers": 1000, "orders_per_customer": 2.0, "order_value": 50.0}
    cur = {"customers": 900, "orders_per_customer": 2.0, "order_value": 55.0}
    out = R("metric_tree_decomposition")(base, cur)
    assert out.loc["TOTAL", "contribution"] == pytest.approx(900 * 2 * 55 - 1000 * 2 * 50)
    assert out.drop("TOTAL")["contribution"].sum() == pytest.approx(out.loc["TOTAL", "contribution"])
    assert out.loc["orders_per_customer", "contribution"] == 0
    assert out.loc["customers", "contribution"] < 0 < out.loc["order_value", "contribution"]
    with pytest.raises(ValueError):
        R("metric_tree_decomposition")({"a": 0}, {"a": 1})


# ---------- added after the Online Retail II case

def test_calendar_adjusted_change(R):
    idx = pd.date_range("2024-04-01", "2025-04-30", freq="D")
    daily = pd.Series(100.0, index=idx)
    daily[pd.to_datetime(["2025-04-10", "2025-04-11"])] = 0.0  # two holidays in the later April
    out = R("calendar_adjusted_change")(daily, ("2024-04-01", "2024-04-30"), ("2025-04-01", "2025-04-30"))
    assert out["base_open_days"] == 30 and out["current_open_days"] == 28
    assert out["per_day_change"] == pytest.approx(0.0)
    assert out["raw_change"] == pytest.approx(-200 / 3000)
    assert out["calendar_share"] == pytest.approx(1.0)
    fixed = R("calendar_adjusted_change")(daily, ("2024-04-01", "2024-04-30"), ("2025-04-01", "2025-04-30"),
                                          open_days={"base": 30, "current": 30})
    assert fixed["calendar_share"] == pytest.approx(0.0)


def test_new_vs_returning_fixed_lookback(R):
    rows = [("a", "2024-01-05", 10), ("a", "2024-06-10", 10), ("b", "2024-06-12", 20),
            ("c", "2023-01-01", 5), ("c", "2024-06-15", 30)]
    df = pd.DataFrame(rows, columns=["cust", "ts", "rev"])
    out = R("new_vs_returning")(df, "cust", "ts", "rev", "2024-06-01", "2024-06-30", lookback_days=180)
    # a was seen in January (within 180 days): returning; b never seen; c last seen 2023: new under this lookback
    assert out["table"].loc["new", "customers"] == 2 and out["table"].loc["returning", "customers"] == 1
    assert out["table"].loc["new", "value"] == 50 and out["history_ok"]
    short_log = df[df["ts"] >= "2024-01-01"]
    assert not R("new_vs_returning")(short_log, "cust", "ts", "rev", "2024-06-01", "2024-06-30", 365)["history_ok"]
