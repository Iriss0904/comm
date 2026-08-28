"""Versioned, leakage-safe construction of multimodal SBI observations.

The builder keeps absent modalities separate from numeric zero.  It always
emits canonical waveform/scalar tensors plus field-level masks, allowing a
later mask-conditioned posterior model to share one input interface across
M0--M4.  Normalization is fitted exclusively on training records.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


PARAMETER_COLUMNS: tuple[str, ...] = (
    "param_Elv_max",
    "param_Erv_max",
    "param_scale_factor",
    "param_Rpulm_scale",
    "param_CQmi",
    "param_CQao",
    "param_CQtri",
    "param_CQpo",
    "param_HR",
    "param_leak_mi",
    "param_leak_ao",
    "param_leak_ti",
    "param_leak_po",
)
CANONICAL_WAVEFORM_CHANNELS: tuple[str, ...] = ("Q_ao", "P_sas", "P_pas")
CANONICAL_SCALAR_COLUMNS: tuple[str, ...] = (
    "HR",
    "SBP",
    "DBP",
    "CO",
    "EDV_lv",
    "ESV_lv",
    "EDV_rv",
    "ESV_rv",
    "sPAP",
    "dPAP",
    "RAP",
    "PCWP",
)
SCALAR_MODALITIES: dict[str, str] = {
    **{name: "bedside" for name in ("HR", "SBP", "DBP", "CO")},
    **{name: "echo" for name in ("EDV_lv", "ESV_lv", "EDV_rv", "ESV_rv")},
    **{name: "right_heart" for name in ("sPAP", "dPAP", "RAP", "PCWP")},
}
MODALITY_ORDER: tuple[str, ...] = ("waveform", "bedside", "echo", "right_heart")


@dataclass(frozen=True)
class ScenarioDefinition:
    """Explicit visible fields for one scenario from the frozen contract."""

    scenario_id: str
    observed_waveforms: tuple[str, ...]
    observed_scalars: tuple[str, ...]

    def __post_init__(self) -> None:
        unknown_waveforms = set(self.observed_waveforms) - set(CANONICAL_WAVEFORM_CHANNELS)
        unknown_scalars = set(self.observed_scalars) - set(CANONICAL_SCALAR_COLUMNS)
        if unknown_waveforms or unknown_scalars:
            raise ValueError(
                f"{self.scenario_id}: unknown fields; waveforms={sorted(unknown_waveforms)}, "
                f"scalars={sorted(unknown_scalars)}"
            )


@dataclass(frozen=True)
class MultimodalCaseRecord:
    case_id: str
    split: str
    timeseries_path: Path
    metrics_path: Path
    parameters: Mapping[str, float]


@dataclass(frozen=True)
class MultimodalNormalizationStats:
    waveform_mean: np.ndarray
    waveform_std: np.ndarray
    scalar_mean: np.ndarray
    scalar_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray


class MultimodalObservationBuilder:
    """Build fixed-shape observations for a particular measurement scenario."""

    def __init__(
        self,
        scenario: ScenarioDefinition,
        *,
        target_columns: Sequence[str],
        sample_rate_hz: int = 125,
        crop_seconds: float = 5.0,
        stats: MultimodalNormalizationStats | None = None,
    ) -> None:
        if not target_columns:
            raise ValueError("At least one target column is required.")
        unknown_targets = set(target_columns) - set(PARAMETER_COLUMNS)
        if unknown_targets:
            raise ValueError(f"Unknown target columns: {sorted(unknown_targets)}")
        if "param_HR" in target_columns and "HR" in scenario.observed_scalars:
            raise ValueError(
                "HR is observed in this scenario and therefore cannot also be a target."
            )
        self.scenario = scenario
        self.target_columns = tuple(target_columns)
        self.sample_rate_hz = sample_rate_hz
        self.crop_seconds = crop_seconds
        self.stats = stats

    def _read_waveforms(self, record: MultimodalCaseRecord) -> tuple[np.ndarray, float, float]:
        n_out = max(2, int(round(self.crop_seconds * self.sample_rate_hz)))
        waveform = np.zeros((len(CANONICAL_WAVEFORM_CHANNELS), n_out), dtype=np.float32)
        if not self.scenario.observed_waveforms:
            return waveform, np.nan, np.nan
        columns = ["time", *self.scenario.observed_waveforms]
        frame = pd.read_parquet(record.timeseries_path, columns=columns).sort_values("time")
        time = frame["time"].to_numpy(dtype=float)
        values = frame[list(self.scenario.observed_waveforms)].to_numpy(dtype=float)
        if len(time) < 2 or not np.isfinite(time).all() or not np.isfinite(values).all():
            raise ValueError(f"{record.case_id}: invalid visible waveform data")
        duration = min(self.crop_seconds, float(time[-1] - time[0]))
        if duration <= 0:
            raise ValueError(f"{record.case_id}: waveform has no positive duration")
        end = float(time[-1])
        start = end - duration  # deterministic final stable window for every split
        sample_time = np.linspace(start, end, n_out, endpoint=False)
        for local_index, channel in enumerate(self.scenario.observed_waveforms):
            canonical_index = CANONICAL_WAVEFORM_CHANNELS.index(channel)
            waveform[canonical_index] = np.interp(sample_time, time, values[:, local_index])
        return waveform, start, end

    def _read_scalars(self, record: MultimodalCaseRecord) -> np.ndarray:
        scalars = np.zeros(len(CANONICAL_SCALAR_COLUMNS), dtype=np.float32)
        if not self.scenario.observed_scalars:
            return scalars
        frame = pd.read_parquet(record.metrics_path, columns=list(self.scenario.observed_scalars))
        if len(frame) != 1:
            raise ValueError(f"{record.case_id}: metrics file must contain exactly one row")
        values = frame.iloc[0]
        for field in self.scenario.observed_scalars:
            value = float(values[field])
            if not np.isfinite(value):
                raise ValueError(f"{record.case_id}: non-finite visible scalar {field}")
            scalars[CANONICAL_SCALAR_COLUMNS.index(field)] = value
        return scalars

    def build(self, record: MultimodalCaseRecord) -> dict[str, np.ndarray | str | float]:
        waveform, crop_start, crop_end = self._read_waveforms(record)
        scalars = self._read_scalars(record)
        waveform_mask = np.asarray(
            [field in self.scenario.observed_waveforms for field in CANONICAL_WAVEFORM_CHANNELS],
            dtype=bool,
        )
        scalar_mask = np.asarray(
            [field in self.scenario.observed_scalars for field in CANONICAL_SCALAR_COLUMNS],
            dtype=bool,
        )
        modality_mask = np.asarray(
            [
                bool(waveform_mask.any()),
                any(SCALAR_MODALITIES[field] == "bedside" for field in self.scenario.observed_scalars),
                any(SCALAR_MODALITIES[field] == "echo" for field in self.scenario.observed_scalars),
                any(SCALAR_MODALITIES[field] == "right_heart" for field in self.scenario.observed_scalars),
            ],
            dtype=bool,
        )
        try:
            theta = np.asarray([record.parameters[column] for column in self.target_columns], dtype=np.float32)
        except KeyError as exc:
            raise ValueError(f"{record.case_id}: missing target {exc.args[0]}") from exc
        if not np.isfinite(theta).all():
            raise ValueError(f"{record.case_id}: non-finite target")
        if self.stats is not None:
            waveform = waveform.copy()
            scalars = scalars.copy()
            waveform[waveform_mask] = (
                waveform[waveform_mask] - self.stats.waveform_mean[waveform_mask, None]
            ) / self.stats.waveform_std[waveform_mask, None]
            scalars[scalar_mask] = (
                scalars[scalar_mask] - self.stats.scalar_mean[scalar_mask]
            ) / self.stats.scalar_std[scalar_mask]
            theta = (theta - self.stats.target_mean) / self.stats.target_std
        return {
            "waveform": waveform.astype(np.float32),
            "waveform_mask": waveform_mask,
            "scalars": scalars.astype(np.float32),
            "scalar_mask": scalar_mask,
            "modality_mask": modality_mask,
            "theta_target": theta.astype(np.float32),
            "case_id": record.case_id,
            "scenario_id": self.scenario.scenario_id,
            "crop_start": crop_start,
            "crop_end": crop_end,
        }


def fit_multimodal_normalization(
    records: Sequence[MultimodalCaseRecord], builder: MultimodalObservationBuilder
) -> MultimodalNormalizationStats:
    """Fit visible-feature and target normalization only on the train split."""
    train_records = [record for record in records if record.split == "train"]
    if not train_records:
        raise ValueError("No train records were supplied.")
    raw = [builder.build(record) for record in train_records]

    def masked_mean_std(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        means = np.zeros(values.shape[1], dtype=np.float32)
        stds = np.ones(values.shape[1], dtype=np.float32)
        for index in range(values.shape[1]):
            selected = values[:, index][mask[:, index]]
            if selected.size:
                means[index] = float(selected.mean())
                std = float(selected.std())
                stds[index] = std if std > 1e-8 else 1.0
        return means, stds

    wave_values = np.stack([item["waveform"] for item in raw])
    wave_masks = np.stack([item["waveform_mask"] for item in raw])
    # Flatten time after selecting only visible channels.
    wave_mean = np.zeros(len(CANONICAL_WAVEFORM_CHANNELS), dtype=np.float32)
    wave_std = np.ones(len(CANONICAL_WAVEFORM_CHANNELS), dtype=np.float32)
    for index in range(len(CANONICAL_WAVEFORM_CHANNELS)):
        selected = wave_values[wave_masks[:, index], index, :].ravel()
        if selected.size:
            wave_mean[index] = float(selected.mean())
            std = float(selected.std())
            wave_std[index] = std if std > 1e-8 else 1.0
    scalar_values = np.stack([item["scalars"] for item in raw])
    scalar_masks = np.stack([item["scalar_mask"] for item in raw])
    scalar_mean, scalar_std = masked_mean_std(scalar_values, scalar_masks)
    targets = np.stack([item["theta_target"] for item in raw])
    target_mean = targets.mean(axis=0).astype(np.float32)
    target_std = targets.std(axis=0).astype(np.float32)
    target_std = np.where(target_std > 1e-8, target_std, 1.0).astype(np.float32)
    return MultimodalNormalizationStats(
        waveform_mean=wave_mean,
        waveform_std=wave_std,
        scalar_mean=scalar_mean,
        scalar_std=scalar_std,
        target_mean=target_mean,
        target_std=target_std,
    )
