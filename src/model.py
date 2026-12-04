"""Deterministic validation-based spread model and residual-scale estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


@dataclass
class BondSpreadModel:
    """Select Ridge or histogram boosting, then estimate local residual scale."""

    seed: int = 42

    def _candidate(self, name: str):
        if name == "ridge":
            return Ridge(alpha=12.0)
        return HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, l2_regularization=4.0,
                                             learning_rate=.08, random_state=self.seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BondSpreadModel":
        """Choose by a deterministic held-out MAE, fit the winner, and train sigma on validation residuals."""
        target = np.asarray(y, dtype=float)
        if len(X) != len(target) or len(target) < 20 or not np.isfinite(target).all():
            raise ValueError("training data must have at least 20 finite targets matching X")
        fit_idx, val_idx = train_test_split(np.arange(len(target)), test_size=.2, random_state=self.seed)
        scores: dict[str, float] = {}
        for name in ("ridge", "hist_gradient_boosting"):
            candidate = self._candidate(name)
            candidate.fit(X.iloc[fit_idx], target[fit_idx])
            scores[name] = mean_absolute_error(target[val_idx], candidate.predict(X.iloc[val_idx]))
        self.model_name = min(scores, key=scores.get)
        self.validation_mae = scores[self.model_name]
        self.model = self._candidate(self.model_name).fit(X, target)
        residual = np.abs(target[val_idx] - self._candidate(self.model_name).fit(
            X.iloc[fit_idx], target[fit_idx]).predict(X.iloc[val_idx]))
        self.sigma_model = Ridge(alpha=30.0).fit(X.iloc[val_idx], np.log(np.maximum(residual, 2.0)))
        self.feature_mean = X.mean().to_numpy(dtype=float)
        self.feature_scale = X.std(ddof=0).replace(0, 1).to_numpy(dtype=float)
        standardized = (X.to_numpy(dtype=float) - self.feature_mean) / self.feature_scale
        if len(standardized) == 0:
            self.reference_points = np.empty((0, X.shape[1]), dtype=float)
        else:
            indices = np.linspace(0, len(standardized) - 1, min(500, len(standardized))).astype(int)
            self.reference_points = standardized[indices]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict spread in basis points."""
        if X.empty:
            return np.empty(0, dtype=float)
        return np.asarray(self.model.predict(X), dtype=float)

    def predict_sigma(self, X: pd.DataFrame) -> np.ndarray:
        """Predict a positive local absolute-residual scale in basis points."""
        if X.empty:
            return np.empty(0, dtype=float)
        return np.maximum(np.exp(self.sigma_model.predict(X)), 2.0)

    def ood_distance(self, X: pd.DataFrame) -> np.ndarray:
        """Return nearest standardized training-row distance, with fixed memory use."""
        if X.empty:
            return np.empty(0, dtype=float)
        points = (X.to_numpy(dtype=float) - self.feature_mean) / self.feature_scale
        return np.sqrt(np.min(np.sum((points[:, None, :] - self.reference_points[None, :, :]) ** 2, axis=2), axis=1))