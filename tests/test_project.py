"""Behavioral and statistical tests for the bond valuation project."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import subprocess
import sys

from src.conformal import NormalizedMondrianConformal, finite_sample_quantile
from src.data_gen import GeneratorConfig, generate_bonds
from src.evaluate import interval_metrics, price_outputs
from src.features import FeatureBuilder
from src.pipeline import fit_run, quote
from src.pricing import accrued_interest, price_from_yield, yield_from_price


@pytest.fixture(scope="session")
def shifted_run():
    return fit_run(42)


@pytest.fixture(scope="session")
def exchangeable_run():
    return fit_run(817, GeneratorConfig(regime_shift_bps=0))


@pytest.mark.parametrize("frequency,tenor,coupon,yield_rate", [
    (1, .25, 0.0, .02), (1, 1.0, .05, .06), (1, 7.3, .11, .13),
    (2, .5, 0.0, .02), (2, 3.7, .085, .07123456789), (2, 15.0, .14, .04),
])
def test_price_yield_round_trip(frequency, tenor, coupon, yield_rate):
    price = price_from_yield(coupon, yield_rate, tenor, frequency)
    recovered = yield_from_price(price, coupon, tenor, frequency)
    assert abs(recovered - yield_rate) < 1e-9


@pytest.mark.parametrize("coupon,yield_rate,tenor", [
    (0.0, 5.0, 100.0),
    (1.0, float(np.nextafter(-.99, np.inf)), 100.0),
    (1.0, 5.0, 3.01),
])
def test_price_domain_corners_are_finite_and_positive(coupon, yield_rate, tenor):
    price = price_from_yield(coupon, yield_rate, tenor)
    assert np.isfinite(price)
    assert price > 0
    assert abs(yield_from_price(price, coupon, tenor) - yield_rate) < 1e-9


def test_original_negative_price_case_is_rejected_as_out_of_domain():
    with pytest.raises(ValueError, match=r"yield_rate.*\(-0.99, 5\]"):
        price_from_yield(1.0, 10.0, 3.49)


def test_price_batch_shape_and_positive_values():
    prices = price_from_yield(np.array([.04, .08]), np.array([.05, .09]), np.array([2.0, 5.0]))
    assert prices.shape == (2,)
    assert np.all(prices > 0)


def test_one_element_price_batch():
    prices = price_from_yield(np.array([.05]), np.array([.06]), np.array([2.0]))
    assert prices.shape == (1,)


def test_accrued_interest_is_zero_on_coupon_date():
    assert accrued_interest(.06, 3.0, 2) == 0


@pytest.mark.parametrize("tenor", [0, -1, float("nan"), float("inf")])
def test_invalid_maturity_rejected(tenor):
    with pytest.raises(ValueError):
        price_from_yield(.05, .06, tenor)


def test_nonfinite_pricing_inputs_rejected():
    with pytest.raises(ValueError, match="finite"):
        price_from_yield(.05, np.inf, 2)


@pytest.mark.parametrize("coupon,yield_rate,tenor,parameter", [
    (1.01, .05, 2, "coupon_rate"), (-.01, .05, 2, "coupon_rate"),
    (1e308, .05, 2, "coupon_rate"), (.05, -.99, 2, "yield_rate"),
    (.05, 5.01, 2, "yield_rate"), (.05, np.nan, 2, "finite"),
    (.05, .05, 100.01, "maturity_years"), (.05, .05, np.inf, "maturity_years"),
])
def test_pricing_domain_violations_raise_clear_value_error(coupon, yield_rate, tenor, parameter):
    with pytest.raises(ValueError, match=parameter):
        price_from_yield(coupon, yield_rate, tenor)


def test_same_seed_generates_identical_rows():
    pd.testing.assert_frame_equal(generate_bonds(123), generate_bonds(123))


def test_generator_has_roughly_sixty_percent_illiquid_bonds():
    data = generate_bonds(42)
    share = (data.trade_count <= 3).mean()
    assert .50 <= share <= .72


def test_time_splits_are_disjoint_and_ordered(shifted_run):
    data = shifted_run["data"]
    assert set(shifted_run["train"].index).isdisjoint(shifted_run["calibration"].index)
    assert set(shifted_run["train"].index).isdisjoint(shifted_run["test"].index)
    assert shifted_run["train"].date.max() < shifted_run["calibration"].date.min()
    assert shifted_run["calibration"].date.max() < shifted_run["test"].date.min()
    assert data.loc[data.split == "test", "regime_shift"].all()


def test_market_shift_is_present(shifted_run):
    data = shifted_run["data"]
    test_mean = data.loc[data.split == "test", "true_spread_bps"].mean()
    train_mean = data.loc[data.split == "train", "true_spread_bps"].mean()
    assert test_mean - train_mean > 70


def test_comparables_use_only_liquid_training_data(shifted_run):
    train = shifted_run["train"]
    builder = shifted_run["builder"]
    eligible = train.loc[train.trade_count > 0].copy()
    eligible["bucket"] = np.floor(eligible.tenor / 2).astype(int)
    key = next(iter(builder._comparables.index))
    expected = eligible.loc[(eligible.rating == key[0]) & (eligible.sector == key[1]) &
                            (eligible.bucket == key[2]), "true_spread_bps"].median()
    assert builder._comparables.loc[key] == expected


def test_comparable_statistics_ignore_nontraining_target_changes(shifted_run):
    reference = shifted_run["data"].copy()
    original = FeatureBuilder(reference)
    reference.loc[reference.split != "train", "true_spread_bps"] = -1e9
    changed = FeatureBuilder(reference)
    pd.testing.assert_series_equal(original._comparables, changed._comparables)


def test_empty_feature_batch_has_fixed_columns(shifted_run):
    features = shifted_run["builder"].transform(shifted_run["test"].iloc[:0])
    assert features.empty
    assert list(features.columns) == list(shifted_run["X_train"].columns)


def test_zero_trade_missing_quote_is_supported(shifted_run):
    row = shifted_run["test"].iloc[[0]].copy()
    row["trade_count"] = 0
    row["last_trade_spread_bps"] = np.nan
    row["last_trade_price"] = np.nan
    features = shifted_run["builder"].transform(row)
    assert features["last_trade_missing"].iloc[0] == 1
    assert np.isfinite(features.to_numpy()).all()


def test_new_issuer_can_be_priced(shifted_run):
    priced = quote(shifted_run, "BBB", "NBFC", 3.5, .095, 200, 120)
    assert priced["price_point"] > 0


def test_ood_reference_has_exact_size_for_default_seed(shifted_run):
    expected = min(500, len(shifted_run["X_train"]))
    assert len(shifted_run["model"].reference_points) == expected


def test_ood_reference_has_exact_size_for_small_config():
    run = fit_run(7, GeneratorConfig(n_bonds=300))
    expected = min(500, len(run["X_train"]))
    assert len(run["model"].reference_points) == expected


def test_unknown_rating_is_rejected(shifted_run):
    row = shifted_run["test"].iloc[[0]].copy()
    row["rating"] = "ZZZ"
    with pytest.raises(ValueError, match="rating"):
        shifted_run["builder"].transform(row)


@pytest.mark.parametrize("field,value", [("coupon", np.nan), ("tenor", np.inf),
                                          ("market_factor_bps", np.nan), ("issue_size", 0)])
def test_invalid_feature_values_are_rejected(shifted_run, field, value):
    row = shifted_run["test"].iloc[[0]].copy()
    row[field] = value
    with pytest.raises(ValueError):
        shifted_run["builder"].transform(row)


def test_finite_sample_quantile_rank():
    assert finite_sample_quantile(np.array([1., 2., 3., 4.]), .4) == 3.


def test_finite_sample_quantile_can_be_infinite_for_small_sample():
    assert np.isinf(finite_sample_quantile(np.array([1., 2.]), .1))


def test_small_mondrian_group_falls_back_to_pooled():
    y = np.arange(60, dtype=float)
    ratings = np.array(["AAA"] * 10 + ["BBB"] * 50)
    illiquid = np.zeros(60, dtype=bool)
    calibrator = NormalizedMondrianConformal(min_group_size=20).fit(y, np.zeros(60),
        np.ones(60), ratings, illiquid)
    assert ("AAA", False) not in calibrator.groups
    assert len(calibrator.group_scores("AAA", False)) == 60


def test_intervals_widen_with_confidence(shifted_run):
    widths = [shifted_run["outputs"][level].interval_width_bps.mean() for level in (.8, .9, .95)]
    assert widths[0] < widths[1] < widths[2]


def test_price_interval_contains_point_and_is_positive(shifted_run):
    output = shifted_run["outputs"][.9]
    assert (output.price_low <= output.price_point).all()
    assert (output.price_point <= output.price_high).all()
    assert (output.price_low > 0).all()


def test_stale_quote_gets_low_confidence(shifted_run):
    priced = quote(shifted_run, "BBB", "NBFC", 3.5, .095, 200, 121)
    assert priced["LOW_CONFIDENCE"] is True


def test_quote_confidence_metadata(shifted_run):
    result = quote(shifted_run, "BBB", "NBFC", 3.5, .095, 200, 30, .95)
    assert result["confidence_level"] == .95
    assert result["price_low"] <= result["price_point"] <= result["price_high"]


def test_extreme_valid_quote_is_finite_ordered_and_positive(shifted_run):
    result = quote(shifted_run, "B", "NBFC", 100.0, 1.0, 10_000_000.0, 1e300)
    prices = np.array([result["price_low"], result["price_point"], result["price_high"]])
    assert np.isfinite(prices).all()
    assert 0 < result["price_low"] <= result["price_point"] <= result["price_high"]


def test_price_outputs_clip_extreme_finite_spreads_to_valid_prices():
    frame = pd.DataFrame({"coupon": [9.5], "risk_free_rate": [1e308],
                          "tenor": [3.5], "days_since_last_trade": [0]})
    result = price_outputs(frame, np.array([1e308]), np.array([-1e308]),
                           np.array([1e308]), np.array([0.0]))
    prices = result[["price_low", "price_point", "price_high"]].to_numpy()
    assert np.isfinite(prices).all()
    assert 0 < prices[0, 0] <= prices[0, 1] <= prices[0, 2] <= 200


@pytest.mark.parametrize("rating,sector,tenor,coupon,issue_size,days_since", [
    ("BAD", "NBFC", 3.5, .095, 200, 120),
    ("BBB", "BAD", 3.5, .095, 200, 120),
    ("BBB", "NBFC", np.nan, .095, 200, 120),
    ("BBB", "NBFC", 3.5, np.inf, 200, 120),
    ("BBB", "NBFC", 3.5, .095, 1e308, 120),
    ("BBB", "NBFC", 3.5, .095, 200, -1),
    ("BBB", "NBFC", 101, .095, 200, 120),
])
def test_quote_invalid_terms_raise_value_error(shifted_run, rating, sector, tenor, coupon, issue_size, days_since):
    with pytest.raises(ValueError):
        quote(shifted_run, rating, sector, tenor, coupon, issue_size, days_since)


@pytest.mark.parametrize("flag,value", [
    ("--tenor", "nan"), ("--tenor", "inf"), ("--tenor", "101"),
    ("--coupon", "101"), ("--issue-size", "inf"),
    ("--rating", "BAD"), ("--sector", "BAD"), ("--days-since-trade", "-1"),
])
def test_cli_invalid_quote_input_exits_two_without_traceback(flag, value):
    command = [sys.executable, "-m", "src.cli", "--rating", "BBB", "--sector", "NBFC",
               "--tenor", "3.5", "--coupon", "9.5", "--issue-size", "200",
               "--days-since-trade", "120", flag, value]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1


def test_unseen_seed_exchangeable_coverage(exchangeable_run):
    run = exchangeable_run
    y = run["test"].true_spread_bps.to_numpy()
    low, high = run["spread_bounds"][.9]
    coverage = np.mean((y >= low) & (y <= high))
    # Three-sigma binomial allowance plus finite sample discreteness at n ~= 1,000.
    assert abs(coverage - .90) < .055


def test_exchangeable_group_coverage_for_populated_ratings(exchangeable_run):
    run = exchangeable_run
    y = run["test"].true_spread_bps.to_numpy()
    low, high = run["spread_bounds"][.9]
    covered = (y >= low) & (y <= high)
    for rating in np.unique(run["test"].rating):
        mask = run["test"].rating.to_numpy() == rating
        if mask.sum() >= 50:
            assert .72 <= covered[mask].mean() <= 1.0


def test_aci_recovers_coverage_after_shift(shifted_run):
    run = shifted_run
    truth = run["test"].true_spread_bps.to_numpy()
    static_low, static_high = run["spread_bounds"][.9]
    static_coverage = np.mean((truth >= static_low) & (truth <= static_high))
    aci_coverage = 1 - run["aci_misses"].mean()
    late_coverage = 1 - run["aci_misses"][len(truth) // 2:].mean()
    assert aci_coverage > static_coverage + .25
    assert late_coverage >= .85


def test_heavy_tailed_exchangeable_noise_keeps_coverage():
    run = fit_run(99, GeneratorConfig(n_bonds=2500, regime_shift_bps=0, noise_scale=35))
    y = run["test"].true_spread_bps.to_numpy()
    low, high = run["spread_bounds"][.9]
    assert np.mean((y >= low) & (y <= high)) > .78


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_generalizes_across_seeds(seed):
    run = fit_run(seed, GeneratorConfig(n_bonds=1600))
    assert np.isfinite(run["outputs"][.9][["price_point", "price_low", "price_high"]].to_numpy()).all()
    assert (run["outputs"][.9].price_low <= run["outputs"][.9].price_high).all()


def test_perturbed_generator_configuration_runs():
    run = fit_run(7, GeneratorConfig(n_bonds=1300, regime_shift_bps=70, noise_scale=31))
    assert len(run["test"]) > 100
    assert run["conformal"].scores.size == len(run["calibration"])


def test_interval_metrics_are_finite():
    result = interval_metrics(np.array([0., 1., 2.]), np.array([-1., 0., 1.]),
                              np.array([1., 2., 3.]), .8)
    assert result["coverage"] == 1
    assert all(np.isfinite(value) for value in result.values())