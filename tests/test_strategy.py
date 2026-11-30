"""Strategy recipes (stage 14): sizing, share, price-volume-mix, sensitivity and the business case,
each against a closed-form answer."""
import numpy as np
import pandas as pd
import pytest


# ---------- market size

def test_market_size_range_brackets_the_product_and_names_the_wide_driver(R):
    drivers = {"buyers": (900, 1000, 1100), "share_reachable": (0.05, 0.20, 0.60), "price": (95, 100, 105)}
    out = R("market_size_range")(drivers, top_down=30000, n_sims=40000, seed=1)
    assert out["likely_product"] == pytest.approx(1000 * 0.20 * 100)
    assert out["p10"] < out["p50"] < out["p90"]
    # the mean of independent triangular drivers is the product of their means
    mean = (3000 / 3) * (0.85 / 3) * 100
    assert out["mean"] == pytest.approx(mean, rel=0.02)
    # the skewed driver pulls the median above the product of likely values
    assert out["p50"] > out["likely_product"]
    shares = out["driver_share_of_spread"]
    assert max(shares, key=shares.get) == "share_reachable" and shares["share_reachable"] > 0.9
    assert sum(shares.values()) == pytest.approx(1)
    assert out["agrees"] and 0.3 < out["top_down_percentile"] < 0.8
    assert R("market_size_range")(drivers, top_down=90000)["agrees"] is False
    assert "agrees" not in R("market_size_range")(drivers)


def test_market_size_range_fixed_drivers_and_bad_input(R):
    out = R("market_size_range")({"a": (10, 10, 10), "b": (3, 3, 3)})
    assert out["p10"] == out["p90"] == 30 and out["driver_share_of_spread"] == {"a": 0.0, "b": 0.0}
    for bad in ({"a": (5, 4, 6)}, {"a": (0, 1, 2)}):
        with pytest.raises(ValueError):
            R("market_size_range")(bad)


# ---------- share vs market

def test_share_growth_decomposition_is_exact(R):
    out = R("share_growth_decomposition")(100, 106, 1000, 1150)
    assert out["share_start"] == pytest.approx(0.10) and out["share_end"] == pytest.approx(106 / 1150)
    assert out["market_effect"] == pytest.approx(15) and out["share_effect"] == pytest.approx(-9)
    assert out["market_effect"] + out["share_effect"] == pytest.approx(out["total_change"]) == 6
    assert out["own_growth"] == pytest.approx(0.06) and out["market_growth"] == pytest.approx(0.15)
    assert out["market_effect_share"] + out["share_effect_share"] == pytest.approx(1)
    # held share in a flat market: nothing to explain
    flat = R("share_growth_decomposition")(50, 50, 500, 500)
    assert flat["market_effect"] == 0 and flat["share_effect"] == 0 and np.isnan(flat["share_effect_share"])
    with pytest.raises(ValueError):
        R("share_growth_decomposition")(1, 1, 0, 10)


# ---------- price, volume, mix

def test_price_volume_mix_adds_up_and_isolates_each_effect(R):
    f = R("price_volume_mix")
    start = pd.DataFrame({"sku": ["basic", "pro"], "units": [100, 100], "asp": [10.0, 20.0]})
    # pure volume: every product doubles
    vol = f(start, start.assign(units=[200, 200]), "sku", "units", "asp")
    assert vol["volume_effect"] == pytest.approx(3000) and vol["mix_effect"] == pytest.approx(0) and vol["price_effect"] == 0
    # pure mix: same units, shifted to the dearer product; average price rises with no price change
    mix = f(start, start.assign(units=[50, 150]), "sku", "units", "asp")
    assert mix["volume_effect"] == 0 and mix["mix_effect"] == pytest.approx(500) and mix["price_effect"] == 0
    # pure price
    price = f(start, start.assign(asp=[11.0, 20.0]), "sku", "units", "asp")
    assert price["price_effect"] == pytest.approx(100) and price["mix_effect"] == pytest.approx(0)
    # every price falls while the average price rises: the mix effect explains it
    end = pd.DataFrame({"sku": ["basic", "pro"], "units": [40, 160], "asp": [9.5, 19.0]})
    out = f(start, end, "sku", "units", "asp")
    assert (end["units"] * end["asp"]).sum() / end["units"].sum() > 15
    assert out["price_effect"] < 0 < out["mix_effect"]
    assert out["volume_effect"] + out["mix_effect"] + out["price_effect"] == pytest.approx(out["revenue_end"] - out["revenue_start"])
    assert out["by_product"]["mix"].sum() == pytest.approx(out["mix_effect"])


def test_price_volume_mix_handles_new_and_dropped_products(R):
    start = pd.DataFrame({"sku": ["a", "b"], "units": [100, 50], "asp": [10.0, 30.0]})
    end = pd.DataFrame({"sku": ["a", "c"], "units": [90, 40], "asp": [10.0, 50.0]})
    out = R("price_volume_mix")(start, end, "sku", "units", "asp")
    assert out["price_effect"] == 0  # no product has a price in both periods that changed
    assert out["volume_effect"] + out["mix_effect"] + out["price_effect"] == pytest.approx(out["revenue_end"] - out["revenue_start"])
    with pytest.raises(ValueError):
        R("price_volume_mix")(pd.concat([start, start]), end, "sku", "units", "asp")


# ---------- sensitivity

def test_sensitivity_tornado_ranks_swings_and_flags_what_flips_the_decision(R):
    def profit(units, price, unit_cost, fixed):
        return units * (price - unit_cost) - fixed

    base = {"units": 1000, "price": 50, "unit_cost": 30, "fixed": 15000}
    ranges = {"units": (700, 1300), "price": (48, 52), "unit_cost": (29, 31), "fixed": (14900, 15100)}
    out = R("sensitivity_tornado")(profit, base, ranges, threshold=0)
    t = out["table"]
    assert out["base_output"] == 5000
    assert list(t.index) == ["units", "price", "unit_cost", "fixed"]
    assert t.loc["units", "swing"] == 12000 and t.loc["price", "swing"] == 4000 and t.loc["fixed", "swing"] == 200
    assert t.loc["units", "output_at_low"] == -1000
    assert list(t["flips"]) == [True, False, False, False]
    assert "flips" not in R("sensitivity_tornado")(profit, base, ranges)["table"].columns
    with pytest.raises(ValueError):
        R("sensitivity_tornado")(profit, base, {"discount": (0, 1)})


# ---------- business case

def test_business_case_range_matches_closed_form_and_widens_with_shared_luck(R):
    f = R("business_case_range")
    flows = [(20, 40, 60)] * 5
    disc = 1.1 ** -np.arange(1, 6)
    sure = f(100, [(40, 40, 40)] * 5, n_sims=2000)
    assert sure["npv_likely"] == pytest.approx(40 * disc.sum() - 100)
    assert sure["npv_p10"] == pytest.approx(sure["npv_p90"]) == pytest.approx(sure["npv_likely"])
    assert sure["prob_loss"] == 0 and sure["payback_year_p50"] == 3 and sure["prob_no_payback"] == 0
    apart = f(100, flows, shared_luck=0.0, n_sims=40000, seed=3)
    together = f(100, flows, shared_luck=1.0, n_sims=40000, seed=3)
    # symmetric ranges: the middle stays put whatever the correlation
    for out in (apart, together):
        assert out["npv_p50"] == pytest.approx(out["npv_likely"], abs=2.0)
    # independent years: variance is the sum of discounted yearly variances (triangular var = 400/6)
    sd_apart = np.sqrt((400 / 6) * (disc ** 2).sum())
    assert (apart["npv_p90"] - apart["npv_p10"]) / 2.563 == pytest.approx(sd_apart, rel=0.06)
    assert together["npv_p90"] - together["npv_p10"] > 1.9 * (apart["npv_p90"] - apart["npv_p10"])
    # fully shared luck: one triangular draw scales every year; its 10th and 90th percentiles are 40 -/+ 40 * (0.5 - sqrt(0.05))
    assert together["npv_p90"] - together["npv_p10"] == pytest.approx(2 * 40 * (0.5 - np.sqrt(0.05)) * disc.sum(), rel=0.03)
    assert together["prob_loss"] > 3 * apart["prob_loss"] > 0
    mid = f(100, flows, shared_luck=0.7, n_sims=40000, seed=3)
    assert apart["prob_loss"] < mid["prob_loss"] < together["prob_loss"]


def test_business_case_range_reports_a_case_that_never_pays_back(R):
    out = R("business_case_range")(500, [(10, 20, 30)] * 4, n_sims=3000)
    assert out["prob_loss"] == 1 and out["payback_year_p50"] is None and out["prob_no_payback"] == 1
    with pytest.raises(ValueError):
        R("business_case_range")(10, [(5, 4, 6)])
    with pytest.raises(ValueError):
        R("business_case_range")(10, [(1, 2, 3)], shared_luck=1.5)


def test_strategy_playbooks_route_to_the_recipes(lib):
    assert {"market_size_range", "share_growth_decomposition", "price_volume_mix", "business_case_range",
            "sensitivity_tornado"} <= set(lib.playbooks[14].recipe_refs)
    assert "issue tree" in lib.playbooks[11].text and "what would have to be true" in lib.playbooks[11].text
    assert "one sentence" in lib.playbooks[15].text
