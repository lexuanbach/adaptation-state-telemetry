"""Post-result repair components kept separate from the frozen v2 core."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


@dataclass
class BenignTailFusion:
    """Direction-agnostic telemetry alarm fused with a supervised score.

    The alarm is activated only when a point exceeds every benign development
    distance.  This is the empirical-CDF threshold ``1 - 1 / n`` and therefore
    has no outcome-tuned hyperparameter.
    """

    features: list[str]
    persistence: int = 2
    scaler: StandardScaler | None = None
    covariance: LedoitWolf | None = None
    reference_distances: np.ndarray | None = None

    def fit(self, benign_development: pd.DataFrame) -> "BenignTailFusion":
        if self.persistence != 2:
            raise ValueError("the registered repair fixes persistence at two observations")
        if len(benign_development) < 2:
            raise ValueError("at least two benign development rows are required")
        values = benign_development[self.features].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("benign development telemetry must be finite")
        self.scaler = StandardScaler().fit(values)
        standardized = self.scaler.transform(values)
        self.covariance = LedoitWolf().fit(standardized)
        self.reference_distances = np.sort(self.covariance.mahalanobis(standardized))
        return self

    @property
    def tail_threshold(self) -> float:
        self._check_fitted()
        assert self.reference_distances is not None
        return 1.0 - 1.0 / len(self.reference_distances)

    def anomaly_tail(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        assert self.scaler is not None
        assert self.covariance is not None
        assert self.reference_distances is not None
        values = frame[self.features].to_numpy(dtype=float)
        distances = self.covariance.mahalanobis(self.scaler.transform(values))
        empirical_cdf = np.searchsorted(
            self.reference_distances, distances, side="right"
        ) / len(self.reference_distances)
        threshold = self.tail_threshold
        raw_tail = np.clip((empirical_cdf - threshold) / (1.0 - threshold), 0.0, 1.0)
        if not {"run_id", "batch"}.issubset(frame.columns):
            raise ValueError("causal persistence requires run_id and batch columns")
        persistent = np.zeros(len(frame), dtype=float)
        batches = frame.batch.to_numpy()
        for positions in frame.groupby("run_id", sort=False).indices.values():
            ordered = np.asarray(positions)[np.argsort(batches[positions])]
            if len(ordered) < self.persistence:
                continue
            previous, current = ordered[:-1], ordered[1:]
            sustained = (
                (raw_tail[previous] > 0)
                & (raw_tail[current] > 0)
                & (batches[current] == batches[previous] + 1)
            )
            persistent[current] = raw_tail[current] * sustained
        return persistent

    def fuse(
        self,
        supervised_probability: np.ndarray,
        external_probability: np.ndarray,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        supervised = np.asarray(supervised_probability, dtype=float)
        external = np.asarray(external_probability, dtype=float)
        if len(supervised) != len(frame) or len(external) != len(frame):
            raise ValueError("probability and telemetry lengths differ")
        corroborated_tail = np.sqrt(
            self.anomaly_tail(frame) * np.clip(external, 0.0, 1.0)
        )
        return np.maximum(np.clip(supervised, 0.0, 1.0), corroborated_tail)

    def specification(self) -> dict[str, object]:
        self._check_fitted()
        assert self.reference_distances is not None
        return {
            "method": "externally corroborated persistent benign-tail fusion",
            "features": self.features,
            "benign_reference_rows": len(self.reference_distances),
            "empirical_cdf_tail_threshold": self.tail_threshold,
            "causal_consecutive_observations": self.persistence,
            "corroboration": "geometric mean of benign-tail alarm and external risk",
            "outcome_tuned_hyperparameters": 0,
        }

    def _check_fitted(self) -> None:
        if self.scaler is None or self.covariance is None or self.reference_distances is None:
            raise RuntimeError("fit must be called before scoring")
