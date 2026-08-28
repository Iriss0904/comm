"""Efficient weighted-kNN empirical posteriors for multimodal feature caches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    order = np.argsort(values)
    ordered_values = values[order]
    cumulative = np.cumsum(weights[order])
    return np.interp(np.asarray(quantiles), cumulative, ordered_values)


@dataclass(frozen=True)
class KNNPosteriorBatch:
    indices: np.ndarray
    weights: np.ndarray
    samples: np.ndarray
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    ess: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower


class MultimodalEmpiricalPosterior:
    """A feature-standardized candidate-library posterior.

    Every returned neighbour is a complete simulation case, so this posterior
    can be passed directly into compatible-twin retrieval without inventing
    nuisance parameters.
    """

    def __init__(self, *, k: int = 128) -> None:
        self.k = k
        self.feature_scaler = StandardScaler()
        self.neighbors: NearestNeighbors | None = None

    def fit(self, features: np.ndarray, theta: np.ndarray) -> "MultimodalEmpiricalPosterior":
        if len(features) != len(theta) or len(features) < 2:
            raise ValueError("features and theta require the same length of at least two")
        self.theta = np.asarray(theta, dtype=np.float32)
        self.train_features = self.feature_scaler.fit_transform(features)
        self.neighbors = NearestNeighbors(n_neighbors=min(self.k, len(features)), algorithm="auto")
        self.neighbors.fit(self.train_features)
        return self

    def posterior(self, features: np.ndarray) -> KNNPosteriorBatch:
        if self.neighbors is None:
            raise RuntimeError("fit must be called before posterior")
        query = self.feature_scaler.transform(features)
        distances, indices = self.neighbors.kneighbors(query, return_distance=True)
        nonzero = np.where(distances > 1e-9, distances, np.nan)
        bandwidth = np.nanmedian(nonzero, axis=1, keepdims=True)
        bandwidth = np.where(np.isfinite(bandwidth) & (bandwidth > 1e-9), bandwidth, 1.0)
        weights = np.exp(-0.5 * (distances / bandwidth) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        samples = self.theta[indices]
        mean = np.einsum("nk,nkd->nd", weights, samples)
        lower = np.empty_like(mean)
        upper = np.empty_like(mean)
        for row in range(len(samples)):
            for dimension in range(samples.shape[2]):
                lower[row, dimension], upper[row, dimension] = weighted_quantile(
                    samples[row, :, dimension], weights[row], (0.05, 0.95)
                )
        ess = 1.0 / np.sum(weights**2, axis=1)
        return KNNPosteriorBatch(indices, weights, samples, mean, lower, upper, ess)


@dataclass(frozen=True)
class HurdlePosteriorBatch:
    presence_probability: np.ndarray
    severity: KNNPosteriorBatch


class HurdleEmpiricalPosterior:
    """Presence classifier plus a positive-case empirical severity posterior."""

    def __init__(self, *, k: int = 128, seed: int = 42) -> None:
        self.k = k
        self.seed = seed

    def fit(self, features: np.ndarray, leak: np.ndarray) -> "HurdleEmpiricalPosterior":
        values = np.asarray(leak, dtype=np.float32).reshape(-1)
        positive = values > 0
        if positive.sum() < 2 or (~positive).sum() < 2:
            raise ValueError("Hurdle fitting requires both presence classes and two positive cases")
        self.classifier = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.06, max_leaf_nodes=24,
            l2_regularization=0.2, random_state=self.seed,
        ).fit(features, positive)
        self.severity_model = MultimodalEmpiricalPosterior(k=self.k).fit(
            features[positive], values[positive, None]
        )
        return self

    def posterior(self, features: np.ndarray) -> HurdlePosteriorBatch:
        probability = self.classifier.predict_proba(features)[:, 1]
        severity = self.severity_model.posterior(features)
        return HurdlePosteriorBatch(probability.astype(np.float32), severity)

    def sample(self, features: np.ndarray, count: int, *, seed: int = 42) -> np.ndarray:
        posterior = self.posterior(features)
        rng = np.random.default_rng(seed)
        result = np.zeros((len(features), count), dtype=np.float32)
        for row in range(len(features)):
            present = rng.random(count) < posterior.presence_probability[row]
            choices = rng.choice(
                posterior.severity.samples.shape[1], size=int(present.sum()), p=posterior.severity.weights[row]
            )
            result[row, present] = posterior.severity.samples[row, choices, 0]
        return result
