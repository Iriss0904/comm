"""Leakage-safe shared tensors for the five-condition joint 13-parameter NPE."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sbi.data.multimodal_observation_builder import (
    CANONICAL_SCALAR_COLUMNS,
    CANONICAL_WAVEFORM_CHANNELS,
    PARAMETER_COLUMNS,
    SCALAR_MODALITIES,
)


@dataclass(frozen=True)
class Joint13TensorData:
    case_ids: np.ndarray
    splits: np.ndarray
    scenario_ids: tuple[str, ...]
    waveform: np.ndarray
    scalars: np.ndarray
    waveform_masks: np.ndarray
    scalar_masks: np.ndarray
    modality_masks: np.ndarray
    known_observed: np.ndarray
    physical_targets: np.ndarray
    core_targets: np.ndarray
    core_transform_mean: np.ndarray
    core_transform_std: np.ndarray
    leak_transform_mean: np.ndarray
    leak_transform_std: np.ndarray
    leak_positive_min: np.ndarray
    prior_min: np.ndarray
    prior_max: np.ndarray
    target_names: tuple[str, ...]

    def split_indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.splits == split)

    def scenario_index(self, scenario_id: str) -> int:
        try:
            return self.scenario_ids.index(scenario_id)
        except ValueError as exc:
            raise ValueError(f"Unknown Scenario {scenario_id}") from exc

    def observation_batch(
        self, indices: np.ndarray, scenario_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Materialize masked observations without duplicating all five cohorts in memory."""
        indices = np.asarray(indices, dtype=int)
        scenario_indices = np.asarray(scenario_indices, dtype=int)
        if indices.shape != scenario_indices.shape:
            raise ValueError("indices and scenario_indices must have identical shapes")
        wave_mask = self.waveform_masks[scenario_indices]
        scalar_mask = self.scalar_masks[scenario_indices]
        waveform = self.waveform[indices] * wave_mask[:, :, None]
        scalars = self.scalars[indices] * scalar_mask
        return waveform, scalars, wave_mask, scalar_mask, self.modality_masks[scenario_indices]

    def inverse_core(self, normalized_log_core: np.ndarray) -> np.ndarray:
        transformed = (
            normalized_log_core * self.core_transform_std + self.core_transform_mean
        )
        transformed = transformed.astype(np.float64)
        unit = np.empty_like(transformed)
        positive = transformed >= 0
        unit[positive] = 1.0 / (1.0 + np.exp(-transformed[positive]))
        exponent = np.exp(transformed[~positive])
        unit[~positive] = exponent / (1.0 + exponent)
        return (self.prior_min[:9] + unit * (self.prior_max[:9] - self.prior_min[:9])).astype(np.float32)


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _prior_bounds(config: dict[str, Any], target_names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    priors = _load_yaml(Path(config["prior_contract"]))
    lower, upper, positive_lower = [], [], []
    for target in target_names:
        name = target.removeprefix("param_")
        spec = priors[name]
        if spec["family"] == "mixture":
            component_lowers = [float(item.get("lower", item.get("value"))) for item in spec["components"]]
            component_uppers = [float(item.get("upper", item.get("value"))) for item in spec["components"]]
            lo, hi = min(component_lowers), max(component_uppers)
            positives = [value for value in component_lowers if value > 0]
            positive_lower.append(min(positives) if positives else np.nan)
        else:
            lo, hi = float(spec["lower"]), float(spec["upper"])
            positive_lower.append(lo if lo > 0 else np.nan)
        lower.append(lo); upper.append(hi)
    return np.asarray(lower, dtype=np.float32), np.asarray(upper, dtype=np.float32), np.asarray(positive_lower, dtype=np.float32)


def load_joint13_tensors(
    config_path: Path = Path("sbi/configs/joint13_npe_v2.yaml"),
) -> Joint13TensorData:
    """Load all five scenarios with preprocessing fitted only on train cases."""
    config = _load_yaml(config_path)
    base_path = Path(config["base_contract"])
    base = _load_yaml(base_path)
    target_names = tuple(config["target_order"])
    if target_names != PARAMETER_COLUMNS:
        raise ValueError("joint13 target_order must match the canonical 13-parameter order")
    if set(target_names) & set(CANONICAL_SCALAR_COLUMNS):
        raise ValueError("Raw target columns must never be scalar feature columns")

    manifest = pd.read_parquet(config["cohort"]["manifest"])
    if "scenario_eligible" in manifest:
        manifest = manifest[manifest["scenario_eligible"].fillna(False)].copy()
    cases = pd.read_csv(config["cohort"]["cases"])
    columns = ["case_id", *CANONICAL_SCALAR_COLUMNS, *target_names]
    data = (
        manifest[["case_id", "split"]]
        .merge(cases[columns], on="case_id", validate="one_to_one")
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    required_splits = tuple(config["cohort"]["required_splits"])
    if set(data["split"].astype(str)) != set(required_splits):
        raise ValueError("Frozen cohort does not contain exactly the required splits")
    actual_sizes = data.groupby("split").size().to_dict()
    expected_sizes = config["cohort"].get("expected_split_sizes", {})
    if expected_sizes and actual_sizes != expected_sizes:
        raise ValueError(f"Unexpected frozen split sizes: {actual_sizes}")
    if data["case_id"].duplicated().any():
        raise ValueError("case_id overlap detected in frozen cohort")

    with np.load(config["cohort"]["waveform_cache"], allow_pickle=False) as cached:
        cached_ids = cached["case_ids"].astype(str)
        cached_channels = tuple(cached["channels"].astype(str))
        waveform = cached["waveforms"].astype(np.float32)
    case_ids = data["case_id"].astype(str).to_numpy()
    if not np.array_equal(cached_ids, case_ids):
        raise ValueError("Waveform cache order differs from the frozen manifest")
    if cached_channels != CANONICAL_WAVEFORM_CHANNELS:
        raise ValueError(f"Unexpected waveform channels: {cached_channels}")

    train = data["split"].eq("train").to_numpy()
    wave_mean = waveform[train].mean(axis=(0, 2), keepdims=True)
    wave_std = waveform[train].std(axis=(0, 2), keepdims=True)
    waveform = ((waveform - wave_mean) / np.maximum(wave_std, 1e-8)).astype(np.float32)
    scalar_values = data.loc[:, list(CANONICAL_SCALAR_COLUMNS)].to_numpy(dtype=np.float32)
    if not np.isfinite(scalar_values).all():
        raise ValueError("Canonical scalar table contains non-finite values")
    scalar_mean = scalar_values[train].mean(axis=0)
    scalar_std = scalar_values[train].std(axis=0)
    scalars = ((scalar_values - scalar_mean) / np.maximum(scalar_std, 1e-8)).astype(np.float32)

    physical = data.loc[:, list(target_names)].to_numpy(dtype=np.float32)
    if not np.isfinite(physical).all() or np.any(physical[:, :9] <= 0) or np.any(physical[:, 9:] < 0):
        raise ValueError("Invalid physical target values for the frozen transforms")
    prior_min, prior_max, positive_min = _prior_bounds(config, target_names)
    tolerance = 1e-5 * np.maximum(prior_max - prior_min, 1.0)
    if np.any(physical < prior_min - tolerance) or np.any(physical > prior_max + tolerance):
        raise ValueError("Physical targets fall outside the configured simulator prior support")
    # A logit of the configured prior coordinate gives an exactly bounded
    # inverse transform. Epsilon is used only in training-space conversion.
    core_unit = (physical[:, :9].astype(np.float64) - prior_min[:9]) / (prior_max[:9] - prior_min[:9])
    core_unit = np.clip(core_unit, 1e-6, 1 - 1e-6)
    core_transformed = np.log(core_unit) - np.log1p(-core_unit)
    core_mean = core_transformed[train].mean(axis=0).astype(np.float32)
    core_std = core_transformed[train].std(axis=0).astype(np.float32)
    core_std = np.maximum(core_std, 1e-8).astype(np.float32)
    core_targets = ((core_transformed - core_mean) / core_std).astype(np.float32)
    leak_mean = np.empty(4, dtype=np.float32)
    leak_std = np.empty(4, dtype=np.float32)
    for leak_index in range(4):
        values = physical[train, 9 + leak_index]
        positive = values > 0
        if positive.sum() < 2:
            raise ValueError(f"Leak {target_names[9 + leak_index]} has fewer than two train positives")
        lower = positive_min[9 + leak_index]
        upper = prior_max[9 + leak_index]
        unit = np.clip((values[positive].astype(np.float64) - lower) / (upper - lower), 1e-6, 1 - 1e-6)
        transformed = np.log(unit) - np.log1p(-unit)
        leak_mean[leak_index] = transformed.mean()
        leak_std[leak_index] = max(float(transformed.std()), 1e-8)

    scenario_ids = tuple(config["scenarios"])
    waveform_masks, scalar_masks, modality_masks, known = [], [], [], []
    for scenario_id in scenario_ids:
        definition = base["scenarios"][scenario_id]
        visible_wave = set(definition["observed_waveforms"])
        visible_scalar = set(definition["observed_scalars"])
        wave_mask = np.asarray([name in visible_wave for name in CANONICAL_WAVEFORM_CHANNELS])
        scalar_mask = np.asarray([name in visible_scalar for name in CANONICAL_SCALAR_COLUMNS])
        modality_mask = np.asarray([
            wave_mask.any(),
            any(SCALAR_MODALITIES[name] == "bedside" for name in visible_scalar),
            any(SCALAR_MODALITIES[name] == "echo" for name in visible_scalar),
            any(SCALAR_MODALITIES[name] == "right_heart" for name in visible_scalar),
        ])
        observed_targets = set(config["known_observed"].get(scenario_id, []))
        if observed_targets - set(target_names):
            raise ValueError(f"{scenario_id}: unknown known_observed target")
        waveform_masks.append(wave_mask)
        scalar_masks.append(scalar_mask)
        modality_masks.append(modality_mask)
        known.append(np.asarray([name in observed_targets for name in target_names]))

    return Joint13TensorData(
        case_ids=case_ids,
        splits=data["split"].astype(str).to_numpy(),
        scenario_ids=scenario_ids,
        waveform=waveform,
        scalars=scalars,
        waveform_masks=np.asarray(waveform_masks, dtype=bool),
        scalar_masks=np.asarray(scalar_masks, dtype=bool),
        modality_masks=np.asarray(modality_masks, dtype=bool),
        known_observed=np.asarray(known, dtype=bool),
        physical_targets=physical,
        core_targets=core_targets,
        core_transform_mean=core_mean,
        core_transform_std=core_std,
        leak_transform_mean=leak_mean,
        leak_transform_std=leak_std,
        leak_positive_min=positive_min[9:],
        prior_min=prior_min,
        prior_max=prior_max,
        target_names=target_names,
    )
