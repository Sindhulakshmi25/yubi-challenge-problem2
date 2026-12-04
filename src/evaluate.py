"""Evaluation metrics for point prices and uncertainty intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .pricing import price_from_yield


CONFIDENCE_LEVELS = (0.80, 0.90, 0.95)


def price_outputs(frame: pd.DataFrame, spread_prediction: np.ndarray, spread_low: np.ndarray,
                  spread_high: np.ndarray, ood_distance: np.ndarray,
                  confidence_level: float = .90) -> pd.DataFrame:
    """Convert spread predictions and bounds into clean prices and confidence flags."""
    prediction, lower, upper, distance = map(lambda value: np.asarray(value, dtype=float),
        (spread_prediction, spread_low, spread_high, ood_distance))
    result_columns = ["price_point", "price_low", "price_high", "confidence_level",
                      "interval_width_bps", "LOW_CONFIDENCE"]
    if frame.empty:
        if any(len(values) for values in (prediction, lower, upper, distance)):
            raise ValueError("empty frame requires empty prediction and distance arrays")
        return pd.DataFrame(index=frame.index, columns=result_columns)
    if any(len(values) != len(frame) for values in (prediction, lower, upper, distance)):
        raise ValueError("prediction, interval, and distance lengths must match frame")
    if not all(np.isfinite(values).all() for values in (prediction, lower, upper, distance)):
        raise ValueError("prediction, interval, and OOD inputs must be finite")
    coupons = frame["coupon"].to_numpy(dtype=float) / 100
    tenors = frame["tenor"].to_numpy(dtype=float)
    risk_free = frame["risk_free_rate"].to_numpy(dtype=float)
    if not all(np.isfinite(values).all() for values in (coupons, tenors, risk_free)):
        raise ValueError("coupon, tenor, and risk_free_rate must be finite")

    spread_min = np.minimum(np.minimum(lower, upper), prediction)
    spread_max = np.maximum(np.maximum(lower, upper), prediction)
    min_yield = np.nextafter(-0.99, np.inf)

    def bounded_yield(spread: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            rates = risk_free + spread / 10000
        if np.isnan(rates).any():
            raise ValueError("yield conversion produced NaN")
        return np.clip(rates, min_yield, 5.0)

    point_yield = bounded_yield(prediction)
    low_yield = bounded_yield(spread_min)
    high_yield = bounded_yield(spread_max)
    point = price_from_yield(coupons, point_yield, tenors, 2)
    low = price_from_yield(coupons, high_yield, tenors, 2)
    high = price_from_yield(coupons, low_yield, tenors, 2)
    point = np.clip(point, 1.0, 200.0)
    low, high = np.clip(low, 1.0, 200.0), np.clip(high, 1.0, 200.0)
    low, high = np.minimum(low, point), np.maximum(high, point)
    width_bps = (high_yield - low_yield) * 10000
    stale = frame["days_since_last_trade"].to_numpy() > 120
    result = pd.DataFrame({"price_point": point, "price_low": low, "price_high": high,
        "confidence_level": confidence_level, "interval_width_bps": width_bps,
        "LOW_CONFIDENCE": (width_bps > 260) | (np.asarray(ood_distance) > 8.0) | stale}, index=frame.index)
    return result


def interval_metrics(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                     confidence: float) -> dict[str, float]:
    """Compute empirical coverage, mean width, pinball loss and Winkler score."""
    actual, lower, upper = map(lambda x: np.asarray(x, dtype=float), (actual, lower, upper))
    alpha = 1 - confidence
    coverage = np.mean((actual >= lower) & (actual <= upper))
    width = upper - lower
    winkler = width + (2 / alpha) * (lower - actual) * (actual < lower) \
        + (2 / alpha) * (actual - upper) * (actual > upper)
    pinball_low = np.maximum((alpha / 2) * (actual - lower), (alpha / 2 - 1) * (actual - lower))
    pinball_high = np.maximum((1 - alpha / 2) * (actual - upper), (-alpha / 2) * (actual - upper))
    return {"coverage": float(coverage), "mean_width": float(np.mean(width)),
            "pinball_loss": float(np.mean(pinball_low + pinball_high)), "winkler_score": float(np.mean(winkler))}


def point_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute price-space and yield-spread-space errors."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return {"mae_price": float(mean_absolute_error(actual[:, 0], predicted[:, 0])),
            "rmse_price": float(np.sqrt(mean_squared_error(actual[:, 0], predicted[:, 0]))),
            "mae_bps": float(mean_absolute_error(actual[:, 1], predicted[:, 1])),
            "rmse_bps": float(np.sqrt(mean_squared_error(actual[:, 1], predicted[:, 1])))}


def group_coverage(frame: pd.DataFrame, covered: np.ndarray) -> dict[str, dict[str, float]]:
    """Return 90% empirical coverage by rating and liquidity group."""
    covered = np.asarray(covered, dtype=bool)
    groups: dict[str, dict[str, float]] = {}
    series_by_group = (("rating", frame["rating"].to_numpy()),
                       ("liquidity", np.where(frame["trade_count"] <= 3, "illiquid", "liquid")))
    for label, series in series_by_group:
        groups[label] = {str(group): float(covered[series == group].mean())
                         for group in pd.unique(series)}
    return groups