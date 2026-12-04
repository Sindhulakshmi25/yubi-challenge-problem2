"""Leakage-conscious tabular features for bond spread prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_gen import RATINGS, SECTORS


@dataclass
class FeatureBuilder:
    """Build model columns using comparable statistics from liquid training bonds only."""

    reference: pd.DataFrame
    tenor_bucket_width: float = 2.0

    def __post_init__(self) -> None:
        eligible = self.reference.loc[(self.reference["split"] == "train")
                                      & (self.reference["trade_count"] > 0)].copy()
        if eligible.empty:
            raise ValueError("reference must contain liquid training bonds")
        eligible["tenor_bucket"] = np.floor(eligible["tenor"] / self.tenor_bucket_width).astype(int)
        self._comparables = eligible.groupby(["rating", "sector", "tenor_bucket"])["true_spread_bps"].median()

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a fixed-column numeric feature matrix for any batch, including empty batches."""
        columns = ["rating_ordinal", *[f"sector_{s}" for s in SECTORS], "tenor", "coupon",
                   "log_issue_size", "seniority", "secured", "days_since_last_trade",
                   "last_trade_spread_bps", "last_trade_missing", "comparable_median_spread_bps",
                   "market_factor_bps"]
        if frame.empty:
            return pd.DataFrame(index=frame.index, columns=columns, dtype=float)
        missing_required = {"rating", "sector", "tenor", "coupon", "issue_size", "seniority", "secured",
                            "days_since_last_trade", "last_trade_spread_bps", "market_factor_bps"} - set(frame.columns)
        if missing_required:
            raise ValueError(f"missing required features: {sorted(missing_required)}")
        invalid_ratings = set(frame["rating"].dropna().astype(str)) - set(RATINGS)
        if invalid_ratings or frame["rating"].isna().any():
            raise ValueError(f"unsupported or missing rating: {sorted(invalid_ratings)}")
        tenor_values = pd.to_numeric(frame["tenor"], errors="coerce")
        coupon_values = pd.to_numeric(frame["coupon"], errors="coerce")
        if (~np.isfinite(tenor_values) | (tenor_values <= 0)).any():
            raise ValueError("tenor must be finite and positive")
        if (~np.isfinite(coupon_values) | (coupon_values < 0)).any():
            raise ValueError("coupon must be finite and non-negative")
        out = pd.DataFrame(index=frame.index)
        out["rating_ordinal"] = pd.Categorical(frame["rating"], categories=RATINGS, ordered=True).codes.clip(0)
        for sector in SECTORS:
            out[f"sector_{sector}"] = (frame["sector"] == sector).astype(float)
        out["tenor"] = tenor_values.astype(float)
        out["coupon"] = coupon_values.astype(float)
        issue_size = pd.to_numeric(frame["issue_size"], errors="coerce")
        if (~np.isfinite(issue_size) | (issue_size <= 0)).any():
            raise ValueError("issue_size must be finite and positive")
        out["log_issue_size"] = np.log(issue_size)
        out["seniority"] = pd.to_numeric(frame["seniority"], errors="coerce")
        out["secured"] = pd.to_numeric(frame["secured"], errors="coerce")
        days = pd.to_numeric(frame["days_since_last_trade"], errors="coerce")
        out["days_since_last_trade"] = days.fillna(365).clip(lower=0)
        last_spread = pd.to_numeric(frame["last_trade_spread_bps"], errors="coerce")
        out["last_trade_missing"] = last_spread.isna().astype(float)
        out["last_trade_spread_bps"] = last_spread.fillna(0)
        bucket = np.floor(tenor_values / self.tenor_bucket_width).astype("Int64")
        keys = pd.Series(list(zip(frame["rating"], frame["sector"], bucket)), index=frame.index)
        out["comparable_median_spread_bps"] = [self._comparables.get(key, np.nan) for key in keys]
        # Unseen buckets receive a training-only global median, never a target-derived test statistic.
        out["comparable_median_spread_bps"] = out["comparable_median_spread_bps"].fillna(
            float(self._comparables.median()))
        out["market_factor_bps"] = pd.to_numeric(frame["market_factor_bps"], errors="coerce")
        values = out.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("features contain NaN or infinity")
        return out.loc[:, columns]