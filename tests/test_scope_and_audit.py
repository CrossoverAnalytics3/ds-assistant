"""Recipes that check the reasoning around a number: whether expected value applies, whether
outcomes are independent, whether a metric stands for its name, where a stock's change came from."""
import sqlite3

import numpy as np
import pandas as pd
import pytest


# ---------- ensemble vs time average

def test_coin_flip_has_positive_expected_value_and_negative_growth(R):
    out = R("ensemble_vs_time_average")([1.5, 0.6], [0.5, 0.5], n_rounds=100, n_sims=20000, seed=1)
    assert out["ensemble_return"] == pytest.approx(0.05)
    assert out["time_average_return"] == pytest.approx(np.sqrt(1.5 * 0.6) - 1)
    # the median path after 100 flips is 50 wins and 50 losses: 0.9 ** 50
    assert out["median_final"] == pytest.approx(0.9 ** 50, rel=0.25)
    assert out["share_of_paths_losing"] > 0.8 and out["prob_ruin"] > 0.8
    # closed form for the growth-maximizing stake on this bet is 25%
    assert out["best_stake_share"] == pytest.approx(0.25, abs=0.011)
    assert "stake too large" in out["verdict"]


def test_same_bet_at_a_small_stake_is_fine_and_a_bad_bet_is_called_bad(R):
    f = R("ensemble_vs_time_average")
    small = f([1.5, 0.6], [0.5, 0.5], stake_share=0.2, n_sims=4000)
    assert small["time_average_return"] > 0 and small["prob_ruin"] < 0.01
    assert "fair guide" in small["verdict"]
    bad = f([1.2, 0.7], [0.5, 0.5], n_sims=2000)
    assert bad["ensemble_return"] < 0 and "bad bet" in bad["verdict"] and bad["best_stake_share"] == 0
    # an outcome that wipes out the whole stake: growth is minus infinity at full exposure
    wipe = f([3.0, 0.0], [0.6, 0.4], n_sims=2000)
    assert wipe["time_average_return"] == -1.0 and 0 < wipe["best_stake_share"] < 1


def test_ensemble_inputs_are_validated(R):
    f = R("ensemble_vs_time_average")
    for args in (([1.5, 0.6], [0.5, 0.6]), ([1.5, -0.1], [0.5, 0.5]), ([1.5], [0.5, 0.5])):
        with pytest.raises(ValueError):
            f(*args)
    with pytest.raises(ValueError):
        f([1.5, 0.6], [0.5, 0.5], stake_share=1.5)


# ---------- clumped outcomes

def test_groups_that_move_together_keep_the_mean_and_widen_the_spread(R):
    p = np.full(100, 0.3)
    groups = np.repeat(np.arange(10), 10)
    out = R("clumped_outcome_simulation")(p, groups, agreement=1.0, risk=0.05, n_sims=20000, seed=2)
    assert out["expected"] == pytest.approx(30)
    assert out["sd_independent"] == pytest.approx(np.sqrt(100 * 0.21), rel=0.05)
    assert out["sd_clumped"] == pytest.approx(10 * np.sqrt(10 * 0.21), rel=0.05)
    assert out["variance_ratio"] == pytest.approx(10, rel=0.1)
    assert out["share_in_groups"] == 1.0
    assert out["safe_count_clumped"] < out["safe_count_independent"]
    # the independent plan promised a 5% shortfall rate and misses it badly
    assert out["shortfall_rate_if_independent_assumed"] > 0.2


def test_no_groups_or_no_agreement_means_no_extra_spread(R):
    f = R("clumped_outcome_simulation")
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.6, 200)
    singles = f(p, np.arange(200), n_sims=10000)
    assert singles["share_in_groups"] == 0 and singles["variance_ratio"] == pytest.approx(1, abs=0.08)
    assert abs(singles["safe_count_clumped"] - singles["safe_count_independent"]) <= 1
    loose = f(p, np.repeat(np.arange(20), 10), agreement=0.0, n_sims=10000)
    assert loose["variance_ratio"] == pytest.approx(1, abs=0.08)
    assert loose["shortfall_rate_if_independent_assumed"] == pytest.approx(0.05, abs=0.03)
    half = f(p, np.repeat(np.arange(20), 10), agreement=0.5, n_sims=10000)
    full = f(p, np.repeat(np.arange(20), 10), agreement=1.0, n_sims=10000)
    assert 1.5 < half["variance_ratio"] < full["variance_ratio"]
    with pytest.raises(ValueError):
        f(p, np.arange(10))


# ---------- proxy metric

def test_proxy_validation_finds_a_real_link_and_a_mix_only_link(R):
    f = R("proxy_metric_validation")
    rng = np.random.default_rng(4)
    n = 6000
    sessions = rng.poisson(5, n)
    kept = (rng.random(n) < 1 / (1 + np.exp(-(sessions - 5) * 0.5))).astype(int)
    real = f(pd.DataFrame({"sessions": sessions, "kept": kept}), "sessions", "kept")
    assert real["spearman"] > 0.3 and real["monotonic"] and real["p_value"] < 1e-6 and real["n"] == n
    assert real["by_segment"] is None and real["sign_consistent"] is None

    # link exists only because one platform is high on both; inside each platform there is none
    platform = np.where(rng.random(n) < 0.5, "ios", "web")
    clicks = rng.normal(np.where(platform == "ios", 10, 4), 1)
    outcome = (rng.random(n) < np.where(platform == "ios", 0.6, 0.2)).astype(int)
    mix = f(pd.DataFrame({"clicks": clicks, "kept": outcome, "platform": platform}),
            "clicks", "kept", segment_col="platform")
    assert mix["spearman"] > 0.25
    assert mix["by_segment"].abs().max() < 0.06

    # a proxy that points the other way inside one segment is flagged
    flipped = np.where(platform == "web", -clicks, clicks)
    y = (rng.random(n) < 1 / (1 + np.exp(-(clicks - clicks.mean())))).astype(int)
    out = f(pd.DataFrame({"x": flipped, "y": y, "platform": platform}), "x", "y", segment_col="platform")
    assert out["sign_consistent"] is False


# ---------- growth accounting

@pytest.fixture(scope="module")
def monthly_activity():
    rng = np.random.default_rng(8)
    rows = []
    for u in range(900):
        first = int(rng.integers(0, 8))
        for m in range(first, 12):
            if m == first or rng.random() < 0.55:
                day = int(rng.integers(1, 28))
                rows.append((u, pd.Timestamp(2024, m + 1, day, int(rng.integers(0, 23)))))
    return pd.DataFrame(rows, columns=["user_id", "ts"])


def test_growth_accounting_identity_and_brute_force(R, monthly_activity):
    out = R("growth_accounting")(monthly_activity, "user_id", "ts", freq="M")
    assert len(out) == 12
    prev_active = out["active"].shift(1).fillna(0)
    assert (out["active"] == prev_active + out["new"] + out["resurrected"] - out["churned"]).all()
    assert (out["active"] == out["new"] + out["retained"] + out["resurrected"]).all()
    assert (out["net_change"] == out["active"] - prev_active).all()
    assert out["new"].iloc[0] == out["active"].iloc[0] and out["new"].sum() == monthly_activity["user_id"].nunique()
    # one month by hand
    m = monthly_activity.assign(month=monthly_activity["ts"].dt.to_period("M"))
    may, apr = set(m.loc[m["month"] == "2024-05", "user_id"]), set(m.loc[m["month"] == "2024-04", "user_id"])
    before = set(m.loc[m["month"] < "2024-05", "user_id"])
    row = out.loc[pd.Period("2024-05")]
    assert row["retained"] == len(may & apr) and row["churned"] == len(apr - may)
    assert row["new"] == len(may - before) and row["resurrected"] == len((may & before) - apr)
    assert row["retention_rate"] == pytest.approx(len(may & apr) / len(apr))
    assert row["quick_ratio"] == pytest.approx((row["new"] + row["resurrected"]) / row["churned"])


def test_growth_accounting_sql_matches_python(R, lib, monthly_activity):
    out = R("growth_accounting")(monthly_activity, "user_id", "ts", freq="M")
    conn = sqlite3.connect(":memory:")
    d = monthly_activity.copy()
    d["ts"] = d["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    d.to_sql("events", conn, index=False)
    sql = pd.read_sql_query(lib.get("growth_accounting").sql, conn).set_index("month")
    assert list(sql.index) == [str(p) for p in out.index]
    for c in ("active", "new", "retained", "resurrected", "churned"):
        assert (sql[c].to_numpy() == out[c].to_numpy()).all(), c


def test_growth_accounting_keeps_an_empty_period(R):
    df = pd.DataFrame({"u": [1, 2, 1], "t": pd.to_datetime(["2024-01-05", "2024-01-09", "2024-03-02"])})
    out = R("growth_accounting")(df, "u", "t")
    assert list(out["active"]) == [2, 0, 1] and list(out["churned"]) == [0, 2, 0]
    assert out["resurrected"].iloc[2] == 1 and np.isnan(out["retention_rate"].iloc[2])


# ---------- response lag

def test_response_lag_recovers_a_known_delay_through_trend_and_weekly_pattern(R):
    rng = np.random.default_rng(5)
    n = 400
    idx = pd.date_range("2023-01-01", periods=n)
    week = np.tile([0, 1, 2, 3, 4, 9, 8], n // 7 + 1)[:n]
    shocks = rng.normal(0, 1, n)
    driver = pd.Series(50 + 0.05 * np.arange(n) + week + shocks, index=idx)
    metric = pd.Series(200 + 0.2 * np.arange(n) + 2 * week + 3 * np.roll(shocks, 5) + rng.normal(0, 1, n), index=idx)
    out = R("response_lag")(driver, metric, max_lag=21, season_length=7)
    assert out["lag"] == 5 and out["significant"] and out["correlation"] > 0.5
    assert len(out["table"]) == 22


def test_response_lag_does_not_call_shared_trend_a_link(R):
    rng = np.random.default_rng(6)
    hits = 0
    for _ in range(40):
        a = pd.Series(np.arange(300) * 0.5 + rng.normal(0, 1, 300))
        b = pd.Series(np.arange(300) * 0.3 + rng.normal(0, 1, 300))
        hits += R("response_lag")(a, b, max_lag=20)["significant"]
        assert a.corr(b) > 0.99  # the raw series look tightly linked
    assert hits <= 5
    with pytest.raises(ValueError):
        R("response_lag")(a.iloc[:40], b.iloc[:40], max_lag=20)


# ---------- nominal to real

def test_nominal_to_real_restates_in_base_prices(R):
    f = R("nominal_to_real")
    rev = pd.Series([100.0, 106.0, 112.0], index=[2021, 2022, 2023])
    cpi = pd.Series([100.0, 108.0, 115.0, 118.0], index=[2021, 2022, 2023, 2024])
    out = f(rev, cpi)
    assert out["nominal_change"] == pytest.approx(0.12) and out["price_change"] == pytest.approx(0.15)
    assert out["real_change"] == pytest.approx(1.12 / 1.15 - 1) and out["real_change"] < 0
    assert out["real"].iloc[-1] == pytest.approx(112) and out["real"].iloc[0] == pytest.approx(115)
    assert f(rev, cpi, base=2021)["real"].iloc[0] == pytest.approx(100)
    with pytest.raises(ValueError):
        f(pd.Series([1.0, 2.0], index=[2019, 2021]), cpi)


def test_audit_playbook_points_at_real_recipes(lib):
    pb = lib.playbooks[10]
    assert {"nominal_to_real", "proxy_metric_validation", "clumped_outcome_simulation",
            "ensemble_vs_time_average", "mix_rate_decomposition"} <= set(pb.recipe_refs)
    for layer in ("Layer 1, the data", "Layer 2, the model", "Layer 3, the motive"):
        assert layer in pb.text
