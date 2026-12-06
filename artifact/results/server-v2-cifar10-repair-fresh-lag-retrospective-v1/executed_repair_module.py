"""Lag-aware post-result repair kept separate from the frozen R1c module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuralops.repair import BenignTailFusion


class LagAwareBenignTailFusion(BenignTailFusion):
    """Corroborate persistent internal tails with recent causal external risk."""

    external_history: int = 6

    def causal_external_max(
        self, external_probability: np.ndarray, frame: pd.DataFrame
    ) -> np.ndarray:
        external = np.asarray(external_probability, dtype=float)
        if len(external) != len(frame):
            raise ValueError("external probability and telemetry lengths differ")
        if not {"run_id", "batch"}.issubset(frame.columns):
            raise ValueError("causal external history requires run_id and batch columns")
        result = np.zeros(len(frame), dtype=float)
        batches = frame.batch.to_numpy()
        for positions in frame.groupby("run_id", sort=False).indices.values():
            ordered = np.asarray(positions)[np.argsort(batches[positions])]
            values = external[ordered]
            for offset, position in enumerate(ordered):
                start = max(0, offset - self.external_history + 1)
                result[position] = float(np.max(values[start : offset + 1]))
        return result

    def fuse(
        self,
        supervised_probability: np.ndarray,
        external_probability: np.ndarray,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        supervised = np.asarray(supervised_probability, dtype=float)
        if len(supervised) != len(frame):
            raise ValueError("supervised probability and telemetry lengths differ")
        recent_external = self.causal_external_max(external_probability, frame)
        corroborated_tail = np.sqrt(
            self.anomaly_tail(frame) * np.clip(recent_external, 0.0, 1.0)
        )
        return np.maximum(np.clip(supervised, 0.0, 1.0), corroborated_tail)

    def specification(self) -> dict[str, object]:
        specification = super().specification()
        specification.update({
            "method": "lag-aware externally corroborated persistent benign-tail fusion",
            "external_history_observations": self.external_history,
            "external_history_rule": "causal rolling maximum within run",
            "corroboration": "geometric mean of persistent benign-tail alarm and causal external-history maximum",
        })
        return specification
