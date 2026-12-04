"""Deterministic bond pricing using 30/360 coupon periods."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


PRICE_FLOOR = 1e-12
MIN_COUPON_RATE = 0.0
MAX_COUPON_RATE = 1.0
MIN_YIELD_RATE = -0.99
MAX_YIELD_RATE = 5.0
MAX_MATURITY_YEARS = 100.0


def accrued_interest(coupon_rate: float, maturity_years: float, frequency: int = 2) -> float:
    """Return accrued interest per 100 par under a regular 30/360 schedule."""
    _validate_terms(coupon_rate, maturity_years, frequency)
    period_days = 360.0 / frequency
    time_to_coupon = (maturity_years * 360.0) % period_days
    elapsed = 0.0 if np.isclose(time_to_coupon, 0.0, atol=1e-10) else period_days - time_to_coupon
    return 100.0 * coupon_rate / frequency * elapsed / period_days


def _validate_terms(coupon_rate: float, maturity_years: float, frequency: int) -> None:
    if not np.isfinite(coupon_rate) or not MIN_COUPON_RATE <= coupon_rate <= MAX_COUPON_RATE:
        raise ValueError("coupon_rate must be finite and in [0, 1]")
    if not np.isfinite(maturity_years) or not 0 < maturity_years <= MAX_MATURITY_YEARS:
        raise ValueError("maturity_years must be finite and in (0, 100]")
    if frequency not in (1, 2):
        raise ValueError("frequency must be 1 (annual) or 2 (semi-annual)")


def price_from_yield(coupon_rate: float | np.ndarray, yield_rate: float | np.ndarray,
                     maturity_years: float | np.ndarray, frequency: int = 2) -> float | np.ndarray:
    """Return clean price per 100 par for annualized decimal yields."""
    coupons, yields, maturities = np.broadcast_arrays(coupon_rate, yield_rate, maturity_years)
    if not np.isfinite(coupons).all():
        raise ValueError("coupon_rate must be finite and in [0, 1]")
    if not np.isfinite(yields).all():
        raise ValueError("yield_rate must be finite and in (-0.99, 5]")
    if not np.isfinite(maturities).all():
        raise ValueError("maturity_years must be finite and in (0, 100]")
    result = np.empty(coupons.shape, dtype=float)
    for index in np.ndindex(coupons.shape):
        coupon, yield_value, maturity = map(float, (coupons[index], yields[index], maturities[index]))
        _validate_terms(coupon, maturity, frequency)
        if not np.isfinite(yield_value) or not MIN_YIELD_RATE < yield_value <= MAX_YIELD_RATE:
            raise ValueError("yield_rate must be finite and in (-0.99, 5]")
        period_days = 360.0 / frequency
        remaining_days = maturity * 360.0
        first = remaining_days % period_days
        if first < 1e-10:
            first = period_days
        count = int(np.ceil((remaining_days - 1e-12) / period_days))
        times = (first + np.arange(count) * period_days) / period_days
        flows = np.full(count, 100.0 * coupon / frequency)
        flows[-1] += 100.0
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                dirty = np.sum(flows / (1.0 + yield_value / frequency) ** times)
                clean = dirty - accrued_interest(coupon, maturity, frequency)
        except FloatingPointError as error:
            raise ValueError("pricing calculation overflowed; check coupon_rate, yield_rate, and maturity_years") from error
        if not np.isfinite(clean):
            raise ValueError("price result must be finite")
        result[index] = max(clean, PRICE_FLOOR)
    return float(result) if result.ndim == 0 else result


def yield_from_price(price: float, coupon_rate: float, maturity_years: float,
                     frequency: int = 2) -> float:
    """Invert clean price with a bracketed root finder."""
    if not np.isfinite(price) or price <= 0:
        raise ValueError("price must be finite and positive")
    _validate_terms(coupon_rate, maturity_years, frequency)
    objective = lambda y: price_from_yield(coupon_rate, y, maturity_years, frequency) - price
    lower, upper = float(np.nextafter(MIN_YIELD_RATE, np.inf)), MAX_YIELD_RATE
    lower_value, upper_value = objective(lower), objective(upper)
    if lower_value == 0:
        return lower
    if upper_value == 0:
        return upper
    if lower_value < 0 or upper_value > 0:
        raise ValueError("price must correspond to yield_rate in (-0.99, 5]")
    return float(brentq(objective, lower, upper, xtol=1e-14, rtol=1e-14, maxiter=200))