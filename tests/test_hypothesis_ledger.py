"""The hypothesis ledger against Bayes' rule worked by hand."""
import numpy as np
import pytest


def test_one_item_with_a_likelihood_ratio_of_4_moves_even_odds_to_80_percent(R):
    out = R("hypothesis_ledger")(["A", "something else"], [{"item": "x", "likelihoods": {"A": 0.8, "something else": 0.2}}])
    assert out["posterior"]["A"] == pytest.approx(0.8) and out["leader"] == "A"
    assert out["leader_margin"] == pytest.approx(0.6) and out["warnings"] == []


def test_evidence_that_fits_everything_moves_nothing_and_is_flagged(R):
    hyp = {"demand fell": 0.5, "channel moved": 0.3, "something else": 0.2}
    vivid = {"item": "everyone in the room says volume dropped", "likelihoods": {h: 0.9 for h in hyp}}
    out = R("hypothesis_ledger")(hyp, [vivid])
    assert out["posterior"] == pytest.approx({"demand fell": 0.5, "channel moved": 0.3, "something else": 0.2})
    assert out["diagnosticity"].iloc[0]["barely_separates"]


def test_reliability_discounts_a_source_and_zero_reliability_counts_for_nothing(R):
    hyp = ["A", "B", "other"]
    item = {"item": "secondhand", "likelihoods": {"A": 0.9, "B": 0.1, "other": 0.5}}
    full = R("hypothesis_ledger")(hyp, [item])["posterior"]["A"]
    half = R("hypothesis_ledger")(hyp, [dict(item, reliability=0.5)])["posterior"]["A"]
    none = R("hypothesis_ledger")(hyp, [dict(item, reliability=0.0)])["posterior"]["A"]
    assert full > half > none == pytest.approx(1 / 3)


def test_one_contradiction_outweighs_several_agreements(R):
    hyp = ["favorite", "rival", "something else"]
    agree = [{"item": f"fits {i}", "likelihoods": {"favorite": 0.6, "rival": 0.5, "something else": 0.5}} for i in range(4)]
    contra = {"item": "hard to explain if favorite", "likelihoods": {"favorite": 0.05, "rival": 0.6, "something else": 0.4}}
    out = R("hypothesis_ledger")(hyp, agree + [contra])
    assert out["leader"] == "rival" and out["most_influential"] == "hard to explain if favorite"


def test_tests_are_ranked_by_how_well_they_separate_the_hypotheses(R):
    hyp = ["A", "B", "something else"]
    tests = [
        {"test": "decisive", "outcomes": {"yes": {"A": 1.0, "B": 0.0, "something else": 0.5}, "no": {"A": 0.0, "B": 1.0, "something else": 0.5}}},
        {"test": "useless", "outcomes": {"yes": {"A": 0.5, "B": 0.5, "something else": 0.5}, "no": {"A": 0.5, "B": 0.5, "something else": 0.5}}},
    ]
    out = R("hypothesis_ledger")(hyp, [], tests)
    assert [t["test"] for t in out["tests"]] == ["decisive", "useless"]
    assert out["tests"][1]["expected_bits"] == pytest.approx(0, abs=1e-12)
    # equal priors over 3: either outcome leaves odds of 2/3 and 1/3, whose entropy is log2(3) - 2/3,
    # so the expected gain is log2(3) - (log2(3) - 2/3) = 2/3 of a bit
    assert out["tests"][0]["expected_bits"] == pytest.approx(2 / 3, abs=1e-9)


def test_guards_and_warnings(R):
    f = R("hypothesis_ledger")
    assert any("something else" in w for w in f(["A", "B"], [])["warnings"])
    assert any("close call" in w for w in f(["A", "B", "other"], [])["warnings"])
    with pytest.raises(ValueError):
        f(["A"], [])
    with pytest.raises(ValueError):
        f(["A", "B"], [{"item": "x", "likelihoods": {"A": 0.5}}])
    with pytest.raises(ValueError):
        f(["A", "B"], [{"item": "x", "likelihoods": {"A": 0.0, "B": 0.0}}])
    with pytest.raises(ValueError):
        f(["A", "B"], [{"item": "x", "likelihoods": {"A": 1.2, "B": 0.1}}])
