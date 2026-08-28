"""Read the frozen multimodal-v1 cohort and Scenario feature caches.

The screen owns construction of the leakage-safe, train-fitted PCA features.
This module is the stable consumer interface for posterior, retrieval, and
measurement-value stages; it verifies the cached ordering against case IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sbi.data.multimodal_observation_builder import PARAMETER_COLUMNS


@dataclass(frozen=True)
class MultimodalV1Dataset:
    case_ids: np.ndarray
    splits: np.ndarray
    features: np.ndarray
    parameters: pd.DataFrame
    scenario_id: str

    def target_array(self, columns: tuple[str, ...]) -> np.ndarray:
        missing = set(columns) - set(self.parameters.columns)
        if missing:
            raise ValueError(f"Missing target columns: {sorted(missing)}")
        return self.parameters.loc[:, list(columns)].to_numpy(dtype=np.float32)

    def mask(self, split: str) -> np.ndarray:
        return self.splits == split


def load_multimodal_v1_dataset(
    scenario_id: str,
    *,
    artifact_root: Path = Path("sbi/artifacts/multimodal_v1"),
    manifest_path: Path = Path("sbi/artifacts/25k/dataset_25k_manifest.parquet"),
    cases_path: Path = Path("dataset_25k/clinical_batch_results_prior_25k/cases.csv"),
    waveform_components: int = 24,
) -> MultimodalV1Dataset:
    """Load a Scenario's fixed feature cache and its aligned full parameters."""
    feature_path = artifact_root / f"{scenario_id}_features_{waveform_components}pc.npz"
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Missing {feature_path}; run screen_multimodal_targets.py for {scenario_id} first."
        )
    manifest = pd.read_parquet(manifest_path)
    if "scenario_eligible" in manifest:
        manifest = manifest[manifest["scenario_eligible"].fillna(False)].copy()
    cases = pd.read_csv(cases_path)
    columns = ["case_id", "split", *PARAMETER_COLUMNS]
    data = manifest[["case_id", "split"]].merge(
        cases[["case_id", *PARAMETER_COLUMNS]], on="case_id", validate="one_to_one"
    ).sort_values("case_id").reset_index(drop=True)
    with np.load(feature_path, allow_pickle=False) as cached:
        features = cached["features"].astype(np.float32, copy=False)
    if len(data) != len(features):
        raise ValueError(
            f"{scenario_id}: cache has {len(features)} rows but frozen cohort has {len(data)} rows"
        )
    parameter_frame = data.loc[:, ["case_id", *PARAMETER_COLUMNS]].copy()
    return MultimodalV1Dataset(
        case_ids=data["case_id"].astype(str).to_numpy(),
        splits=data["split"].astype(str).to_numpy(),
        features=features,
        parameters=parameter_frame,
        scenario_id=scenario_id,
    )
