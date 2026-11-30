"""Checks that hold judgment: an untied numerator, a before-and-after against placebo splits,
and small-group rates pooled toward the average."""
import numpy as np
import pandas as pd
import pytest


def weekly(n=13, seed=0):
    rng = np.random.default_rng(seed)
    systems = np.r_[np.full(7, 40000.0), np.full(n - 7, 22000.0)] * rng.uniform(0.95, 1.05, n)
    tied = rng.binomial(systems.astype(int), 0.09).astype(float)     # behavior: flat 9%
    untied = rng.normal(3000, 250, n)                                # a subscription line, no device under it
    return pd.DataFrame({"week": [f"P{i + 1:02d}" for i in range(n)], "systems": systems, "tied": tied, "untied": untied})


def test_untied_numerator_explains_a_rise_that_behavior_did_not_cause(R):
    out = R("untied_numerator_check")(weekly(), "week", ["tied"], ["untied"], "systems", "P08")
    assert out["denominator_change"] < -0.40
    assert out["ratio_after"] - out["ratio_before"] > 0.04
    assert abs(out["tied_ratio_change"]) < 0.005
    assert out["share_of_change_from_untied"] > 0.9
    assert "arithmetic" in out["verdict"]
    assert len(out["by_period"]) == 13 and out["by_period"]["tied_ratio"].between(0.08, 0.10).all()


def test_untied_numerator_reports_a_real_behavior_change(R):
    d = weekly(seed=1)
    d.loc[7:, "tied"] = d.loc[7:, "systems"] * 0.20
    d["untied"] = 0.0
    out = R("untied_numerator_check")(d, "week", ["tied"], [], "systems", "P08")
    assert out["tied_ratio_change"] > 0.05 and out["share_of_change_from_untied"] == pytest.approx(0, abs=1e-9)
    assert "behavior changed" in out["verdict"]
    half = R("untied_numerator_check")(d, "week", ["tied"], [], "systems")
    assert half["tied_ratio_after"] > half["tied_ratio_before"]
    with pytest.raises(ValueError):
        R("untied_numerator_check")(d, "week", ["tied"], [], "systems", "P99")


def test_before_after_placebo_calls_noise_noise_and_finds_a_real_step(R):
    f = R("before_after_placebo")
    rng = np.random.default_rng(3)
    noise = pd.DataFrame({"w": range(20), "y": rng.normal(10, 1, 20).cumsum() * 0.1 + rng.normal(0, 1, 20)})
    out = f(noise, "w", "y", None, 10)
    assert out["n_splits"] == len(out["placebo"]) + 1 == 15
    assert out["share_as_large"] >= 1 / 3 and "isn't evidence" in out["verdict"]
    step = pd.DataFrame({"w": range(20), "y": np.r_[rng.normal(10, 0.3, 10), rng.normal(13, 0.3, 10)]})
    out = f(step, "w", "y", None, 10)
    assert out["rank"] == 1 and out["share_as_large"] == 0 and out["change"] == pytest.approx(3, abs=0.4)
    # ratio form: numerator and denominator summed on each side
    d = weekly(seed=4)
    r = f(d, "week", "tied", "systems", "P08")
    assert abs(r["change"]) < 0.01 and r["n_splits"] == 8
    with pytest.raises(ValueError):
        f(d, "week", "tied", "systems", "P02")


def test_pooled_group_rates_shrinks_small_groups_and_keeps_big_ones(R):
    rng = np.random.default_rng(7)
    sizes = np.r_[np.full(5, 20000), np.full(15, 30)]
    true = np.r_[rng.uniform(0.10, 0.20, 5), np.full(15, 0.15)]
    succ = rng.binomial(sizes, true)
    df = pd.DataFrame({"g": [f"g{i}" for i in range(20)], "s": succ, "n": sizes})
    out = R("pooled_group_rates")(df, "g", "s", "n", level=0.9, min_trials=100)
    t = out["table"]
    big, small = t[~t.low_sample], t[t.low_sample]
    assert len(big) == 5 and len(small) == 15
    assert (big.raw - big.pooled).abs().max() < 0.002
    assert (small.raw - out["overall_rate"]).abs().mean() > 2 * (small.pooled - out["overall_rate"]).abs().mean()
    assert ((t.low <= t.pooled) & (t.pooled <= t.high)).all()
    assert (small.high - small.low).min() > (big.high - big.low).max()
    # pooled errors beat raw errors for the small groups
    truth = pd.Series(true, index=df.g)
    assert ((small.pooled - truth[small.index]) ** 2).mean() < ((small.raw - truth[small.index]) ** 2).mean()
    with pytest.raises(ValueError):
        R("pooled_group_rates")(pd.DataFrame({"g": ["a"], "s": [5], "n": [3]}), "g", "s", "n")
