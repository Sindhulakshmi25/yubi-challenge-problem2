"""Normalized Mondrian split conformal intervals and online ACI updates."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the split-conformal order statistic, including infinity if no finite bound exists."""
    values = np.sort(np.asarray(scores, dtype=float))
    if not 0 < alpha < 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("alpha must be in (0, 1) and scores must be a non-empty finite array")
    rank = ceil((len(values) + 1) * (1 - alpha))
    return float(values[rank - 1]) if rank <= len(values) else float("inf")


@dataclass
class NormalizedMondrianConformal:
    """Calibrate absolute normalized residuals by rating and liquidity status."""

    min_group_size: int = 40

    def fit(self, y: np.ndarray, prediction: np.ndarray, sigma: np.ndarray,
            ratings: np.ndarray, illiquid: np.ndarray) -> "NormalizedMondrianConformal":
        """Fit calibration scores without refitting the predictive model."""
        y, prediction, sigma = map(lambda x: np.asarray(x, dtype=float), (y, prediction, sigma))
        ratings, illiquid = np.asarray(ratings), np.asarray(illiquid, dtype=bool)
        if not (len(y) == len(prediction) == len(sigma) == len(ratings) == len(illiquid)):
            raise ValueError("calibration inputs must have equal lengths")
        if len(y) == 0 or not all(np.isfinite(v).all() for v in (y, prediction, sigma)) or (sigma <= 0).any():
            raise ValueError("calibration values must be non-empty, finite, and have positive scales")
        self.scores = np.abs(y - prediction) / sigma
        self.ratings = ratings.copy()
        self.illiquid = illiquid.copy()
        self.groups: dict[tuple[str, bool], np.ndarray] = {}
        for rating in np.unique(ratings):
            for liquidity in (False, True):
                mask = (ratings == rating) & (illiquid == liquidity)
                if mask.sum() >= self.min_group_size:
                    self.groups[(str(rating), liquidity)] = self.scores[mask]
        return self

    def group_scores(self, rating: str, illiquid: bool) -> np.ndarray:
        """Use a sufficiently populated Mondrian cell or the pooled calibration set."""
        return self.groups.get((str(rating), bool(illiquid)), self.scores)

    def quantile(self, rating: str, illiquid: bool, alpha: float) -> float:
        """Get a finite-sample normalized residual quantile."""
        group = self.group_scores(rating, illiquid)
        value = finite_sample_quantile(group, alpha)
        if not np.isfinite(value) and len(group) != len(self.scores):
            value = finite_sample_quantile(self.scores, alpha)
        return value

    def interval(self, prediction: np.ndarray, sigma: np.ndarray, ratings: np.ndarray,
                 illiquid: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Return spread-space lower and upper bounds."""
        prediction, sigma = np.asarray(prediction, dtype=float), np.asarray(sigma, dtype=float)
        lower = np.empty(len(prediction))
        upper = np.empty(len(prediction))
        for i, (rating, is_illiquid) in enumerate(zip(ratings, illiquid)):
            width = self.quantile(str(rating), bool(is_illiquid), alpha) * sigma[i]
            lower[i], upper[i] = prediction[i] - width, prediction[i] + width
        return lower, upper


def run_aci(scores: np.ndarray, calibration: NormalizedMondrianConformal,
            ratings: np.ndarray, illiquid: np.ndarray, target_alpha: float = .10,
            learning_rate: float = .02) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run online ACI, updating alpha only after the current outcome is observed.

    The input scores are realized normalized errors. Each bound uses calibration
    scores plus only prior test scores; current and future outcomes are excluded.
    """
    scores = np.asarray(scores, dtype=float)
    if not 0 < target_alpha < 1 or not 0 < learning_rate <= 1:
        raise ValueError("target_alpha must be in (0, 1) and learning_rate in (0, 1]")
    if len(scores) != len(ratings) or len(scores) != len(illiquid) or not np.isfinite(scores).all():
        raise ValueError("ACI inputs must have matching lengths and finite scores")
    alpha = float(target_alpha)
    alphas, misses, bounds = np.empty(len(scores)), np.empty(len(scores), dtype=bool), np.empty(len(scores))
    past_scores: list[float] = []
    past_groups: list[tuple[str, bool]] = []
    for i, (score, rating, liquid_flag) in enumerate(zip(scores, ratings, illiquid)):
        key = (str(rating), bool(liquid_flag))
        use_group = key in calibration.groups
        base = calibration.group_scores(*key)
        prior = [value for value, group in zip(past_scores, past_groups)
                 if group == key] if use_group else past_scores
        adaptive_scores = np.concatenate((base, np.asarray(prior, dtype=float)))
        alphas[i] = alpha
        bounds[i] = finite_sample_quantile(adaptive_scores, alpha)
        if not np.isfinite(bounds[i]):
            adaptive_scores = np.concatenate((calibration.scores, np.asarray(past_scores, dtype=float)))
            bounds[i] = finite_sample_quantile(adaptive_scores, alpha)
        if not np.isfinite(bounds[i]):
            bounds[i] = float(np.max(adaptive_scores))
        misses[i] = score > bounds[i]
        alpha = float(np.clip(alpha + learning_rate * (target_alpha - misses[i]), .005, .50))
        past_scores.append(float(score))
        past_groups.append(key)
    return alphas, misses, bounds