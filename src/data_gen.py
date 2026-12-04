"""Deterministic synthetic bond data with temporal splits and a test regime shift."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B")
SECTORS = ("BANK", "NBFC", "ENERGY", "INFRA", "AUTO", "UTILITIES")
RATING_SPREAD_BPS = {"AAA": 45.0, "AA": 70.0, "A": 105.0, "BBB": 165.0, "BB": 285.0, "B": 470.0}


@dataclass(frozen=True)
class GeneratorConfig:
    """Controls the size and difficulty of one synthetic panel."""

    n_bonds: int = 5000
    regime_shift_bps: float = 125.0
    noise_scale: float = 24.0


def generate_bonds(seed: int = 42, config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate bond observations, assigning each row to a time-based split."""
    config = config or GeneratorConfig()
    if config.n_bonds < 30:
        raise ValueError("n_bonds must be at least 30")
    rng = np.random.default_rng(seed)
    n = config.n_bonds
    rating = rng.choice(RATINGS, n, p=[.08, .14, .22, .27, .19, .10])
    sector = rng.choice(SECTORS, n)
    issuer = rng.integers(0, max(80, n // 12), n)
    tenor = rng.uniform(.25, 15.0, n)
    coupon = np.clip(4.0 + tenor * .27 + rng.normal(0, 1.8, n), 0.0, 14.0)
    issue_size = np.exp(rng.uniform(np.log(20), np.log(5000), n))
    seniority = rng.choice([0, 1, 2], n, p=[.12, .68, .20])
    secured = rng.binomial(1, .34, n)

    split_draw = rng.random(n)
    split = np.where(split_draw < .60, "train", np.where(split_draw < .80, "calibration", "test"))
    dates = np.empty(n, dtype="datetime64[D]")
    windows = {"train": ("2020-01-01", "2021-12-31"), "calibration": ("2022-01-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")}
    for name, (start, end) in windows.items():
        mask = split == name
        low, high = np.datetime64(start), np.datetime64(end)
        dates[mask] = low + rng.integers(0, int((high - low).astype(int)) + 1, mask.sum()).astype("timedelta64[D]")

    day_number = (dates - np.datetime64("2020-01-01")).astype("timedelta64[D]").astype(int)
    common_market = 22.0 * np.sin(day_number / 115.0) + 12.0 * np.cos(day_number / 365.0)
    market_factor = common_market + rng.normal(0, 8, n)
    is_test = split == "test"
    rating_term = np.array([RATING_SPREAD_BPS[r] for r in rating])
    sector_effects = {name: effect for name, effect in zip(SECTORS, [-16, 24, 8, 18, -7, -21])}
    issuer_effect_map = rng.normal(0, 19, max(80, n // 12))
    issuer_effect = issuer_effect_map[issuer]
    tenor_effect = 4.2 * tenor + 2.0 * np.sqrt(tenor)
    seniority_effect = np.choose(seniority, [18.0, 0.0, -13.0])
    scale = config.noise_scale * (1.0 + .11 * np.array([RATINGS.index(r) for r in rating]) + .055 * tenor)
    noise = rng.standard_t(5, n) * scale / np.sqrt(5 / 3)
    true_spread = (rating_term + np.array([sector_effects[s] for s in sector]) + tenor_effect
                   + issuer_effect + seniority_effect - 10.0 * secured + market_factor
                   + noise + is_test * config.regime_shift_bps)
    true_spread = np.maximum(true_spread, 8.0)

    rating_index = np.array([RATINGS.index(r) for r in rating])
    trade_rate = 10.5 * np.sqrt(issue_size / 1000) * np.exp(-.28 * rating_index)
    trade_count = rng.poisson(np.clip(trade_rate, .05, 18.0))
    days_since = np.where(trade_count == 0, rng.integers(90, 366, n),
                          rng.integers(0, 181, n) + 35 * (trade_count == 1))
    days_since = np.minimum(days_since, 730)
    stale_spread = np.maximum(true_spread - is_test * config.regime_shift_bps
                              - market_factor * np.minimum(days_since, 180) / 365
                              + rng.normal(0, 12, n), 5)
    rf = .035 + .0012 * np.minimum(tenor, 10)
    last_trade_price = np.full(n, np.nan)
    from .pricing import price_from_yield
    traded = trade_count > 0
    last_trade_price[traded] = price_from_yield(coupon[traded] / 100,
        rf[traded] + stale_spread[traded] / 10000, tenor[traded], frequency=2)
    return pd.DataFrame({
        "bond_id": [f"B{i:05d}" for i in range(n)], "issuer_id": issuer, "rating": rating,
        "sector": sector, "tenor": tenor, "coupon": coupon, "issue_size": issue_size,
        "seniority": seniority, "secured": secured, "trade_count": trade_count,
        "days_since_last_trade": days_since, "last_trade_price": last_trade_price,
        "last_trade_spread_bps": np.where(traded, stale_spread, np.nan),
        "market_factor_bps": market_factor, "risk_free_rate": rf, "true_spread_bps": true_spread,
        "split": split, "date": pd.to_datetime(dates), "regime_shift": is_test,
    })