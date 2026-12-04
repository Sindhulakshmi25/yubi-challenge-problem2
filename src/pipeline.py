"""Train, calibrate, and evaluate one deterministic seed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import NormalizedMondrianConformal, run_aci
from .data_gen import GeneratorConfig, SECTORS, generate_bonds
from .evaluate import CONFIDENCE_LEVELS, interval_metrics, price_outputs
from .features import FeatureBuilder
from .model import BondSpreadModel
from .pricing import price_from_yield


MAX_ISSUE_SIZE = 10_000_000.0
MAX_DAYS_SINCE_TRADE = 36_500.0


def fit_run(seed: int = 42, config: GeneratorConfig | None = None) -> dict:
    """Fit on train, calibrate on calibration, and return predictions for test rows."""
    data = generate_bonds(seed, config)
    train = data.loc[data.split == "train"].copy()
    calibration = data.loc[data.split == "calibration"].copy()
    test = data.loc[data.split == "test"].copy().sort_values("date").copy()
    if min(len(train), len(calibration), len(test)) < 20:
        raise ValueError("each temporal split needs at least 20 observations")
    builder = FeatureBuilder(train)
    X_train, X_cal, X_test = (builder.transform(part) for part in (train, calibration, test))
    model = BondSpreadModel(seed).fit(X_train, train.true_spread_bps.to_numpy())
    y_cal = calibration.true_spread_bps.to_numpy()
    p_cal, s_cal = model.predict(X_cal), model.predict_sigma(X_cal)
    illiquid_cal = calibration.trade_count.to_numpy() <= 3
    conformal = NormalizedMondrianConformal().fit(y_cal, p_cal, s_cal,
        calibration.rating.to_numpy(), illiquid_cal)
    prediction, sigma = model.predict(X_test), model.predict_sigma(X_test)
    illiquid_test = test.trade_count.to_numpy() <= 3
    spread_bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    outputs: dict[float, pd.DataFrame] = {}
    for confidence in CONFIDENCE_LEVELS:
        bounds = conformal.interval(prediction, sigma, test.rating.to_numpy(), illiquid_test, 1 - confidence)
        spread_bounds[confidence] = bounds
        outputs[confidence] = price_outputs(test, prediction, *bounds, model.ood_distance(X_test), confidence)

    normalized_errors = np.abs(test.true_spread_bps.to_numpy() - prediction) / sigma
    _, aci_misses, aci_quantiles = run_aci(normalized_errors, conformal, test.rating.to_numpy(),
        illiquid_test, target_alpha=.10, learning_rate=.02)
    aci_low, aci_high = prediction - aci_quantiles * sigma, prediction + aci_quantiles * sigma
    aci_output = price_outputs(test, prediction, aci_low, aci_high, model.ood_distance(X_test), .90)

    actual_price = price_from_yield(test.coupon.to_numpy() / 100,
        test.risk_free_rate.to_numpy() + test.true_spread_bps.to_numpy() / 10000,
        test.tenor.to_numpy(), 2)
    result = {"seed": seed, "data": data, "train": train, "calibration": calibration, "test": test,
        "builder": builder, "model": model, "conformal": conformal, "prediction": prediction,
        "sigma": sigma, "outputs": outputs, "spread_bounds": spread_bounds,
        "aci_output": aci_output, "aci_misses": aci_misses, "aci_low": aci_low, "aci_high": aci_high,
        "actual_price": actual_price, "X_train": X_train, "X_test": X_test}
    return result


def validate_quote_inputs(rating: str, sector: str, tenor: float, coupon: float,
                          issue_size: float, days_since_trade: int | float,
                          confidence: float = .90) -> float:
    """Validate quote terms and return trade age capped at 100 years for stable features."""
    if rating not in ("AAA", "AA", "A", "BBB", "BB", "B"):
        raise ValueError("rating must be one of AAA, AA, A, BBB, BB, B")
    if sector not in SECTORS:
        raise ValueError(f"sector must be one of {', '.join(SECTORS)}")
    if not np.isfinite(tenor) or not 0 < tenor <= 100:
        raise ValueError("tenor must be finite and in (0, 100]")
    if not np.isfinite(coupon) or not 0 <= coupon <= 1:
        raise ValueError("coupon must be finite and in [0, 1]")
    if not np.isfinite(issue_size) or not 0 < issue_size <= MAX_ISSUE_SIZE:
        raise ValueError(f"issue_size must be finite and in (0, {MAX_ISSUE_SIZE:g}]")
    try:
        days = float(days_since_trade)
    except (TypeError, ValueError) as error:
        raise ValueError("days_since_trade must be finite and >= 0") from error
    if not np.isfinite(days) or days < 0:
        raise ValueError("days_since_trade must be finite and >= 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return min(days, MAX_DAYS_SINCE_TRADE)


def quote(run: dict, rating: str, sector: str, tenor: float, coupon: float, issue_size: float,
          days_since_trade: int | float, confidence: float = .90) -> dict[str, float | bool]:
    """Price a bond; coupon is a decimal rate and extreme valid trade ages are clipped."""
    clipped_days = validate_quote_inputs(rating, sector, tenor, coupon, issue_size,
                                         days_since_trade, confidence)
    row = pd.DataFrame([{"rating": rating, "sector": sector, "tenor": tenor, "coupon": coupon,
        "issue_size": issue_size, "seniority": 1, "secured": 0,
        "days_since_last_trade": clipped_days, "last_trade_spread_bps": np.nan,
        "market_factor_bps": float(run["train"].market_factor_bps.median()),
        "trade_count": 0, "risk_free_rate": .035 + .0012 * min(tenor, 10)}])
    row["coupon"] *= 100
    X = run["builder"].transform(row)
    spread = float(run["model"].predict(X)[0])
    sigma = float(run["model"].predict_sigma(X)[0])
    lower, upper = run["conformal"].interval(np.array([spread]), np.array([sigma]), np.array([rating]),
        np.array([True]), 1 - confidence)
    products = price_outputs(row, np.array([spread]), lower, upper,
        run["model"].ood_distance(X), confidence).iloc[0]
    return {key: (bool(value) if key == "LOW_CONFIDENCE" else float(value)) for key, value in products.items()}