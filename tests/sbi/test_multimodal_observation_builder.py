from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbi.data.multimodal_observation_builder import (
    CANONICAL_SCALAR_COLUMNS,
    CANONICAL_WAVEFORM_CHANNELS,
    MultimodalCaseRecord,
    MultimodalObservationBuilder,
    ScenarioDefinition,
    fit_multimodal_normalization,
)


def _record(tmp_path: Path, case_id: str, split: str, offset: float = 0.0) -> MultimodalCaseRecord:
    timeseries_path = tmp_path / f"{case_id}_timeseries.parquet"
    metrics_path = tmp_path / f"{case_id}_metrics.parquet"
    time = np.linspace(10.0, 15.0, 501)
    pd.DataFrame(
        {"time": time, "Q_ao": time + offset, "P_sas": 2 * time + offset, "P_pas": 3 * time}
    ).to_parquet(timeseries_path)
    pd.DataFrame(
        [{
            "HR": 60.0 + offset,
            "SBP": 100.0 + offset,
            "DBP": 70.0 + offset,
            "CO": 5.0 + offset,
            "EDV_lv": 120.0 + offset,
            "ESV_lv": 50.0 + offset,
            "EDV_rv": 130.0 + offset,
            "ESV_rv": 60.0 + offset,
            "sPAP": 30.0 + offset,
            "dPAP": 10.0 + offset,
            "RAP": 6.0 + offset,
            "PCWP": 12.0 + offset,
        }]
    ).to_parquet(metrics_path)
    return MultimodalCaseRecord(
        case_id=case_id,
        split=split,
        timeseries_path=timeseries_path,
        metrics_path=metrics_path,
        parameters={"param_Elv_max": 2.0 + offset, "param_scale_factor": 1.0 + offset},
    )


def test_builder_uses_masks_for_missing_modalities_and_deterministic_crop(tmp_path: Path) -> None:
    record = _record(tmp_path, "case_1", "test")
    scenario = ScenarioDefinition("M2", ("Q_ao", "P_sas"), ("HR", "SBP", "DBP", "CO"))
    builder = MultimodalObservationBuilder(
        scenario, target_columns=("param_Elv_max", "param_scale_factor"), sample_rate_hz=10
    )
    item = builder.build(record)
    assert item["waveform"].shape == (len(CANONICAL_WAVEFORM_CHANNELS), 50)
    assert item["waveform_mask"].tolist() == [True, True, False]
    assert item["scalar_mask"].tolist() == [True, True, True, True] + [False] * 8
    assert item["modality_mask"].tolist() == [True, True, False, False]
    assert item["crop_start"] == 10.0
    assert item["crop_end"] == 15.0
    assert np.all(item["waveform"][2] == 0)
    assert np.all(item["scalars"][4:] == 0)


def test_normalization_is_fit_only_on_train_records(tmp_path: Path) -> None:
    train_a = _record(tmp_path, "train_a", "train", 0.0)
    train_b = _record(tmp_path, "train_b", "train", 10.0)
    test = _record(tmp_path, "test", "test", 1000.0)
    scenario = ScenarioDefinition("M1", (), ("HR", "SBP", "DBP", "CO"))
    raw_builder = MultimodalObservationBuilder(scenario, target_columns=("param_Elv_max",))
    stats = fit_multimodal_normalization([train_a, train_b, test], raw_builder)
    assert stats.scalar_mean[CANONICAL_SCALAR_COLUMNS.index("HR")] == pytest.approx(65.0)
    normalized = MultimodalObservationBuilder(
        scenario, target_columns=("param_Elv_max",), stats=stats
    ).build(train_a)
    assert normalized["waveform_mask"].tolist() == [False] * len(CANONICAL_WAVEFORM_CHANNELS)
    assert normalized["scalars"][CANONICAL_SCALAR_COLUMNS.index("HR")] == pytest.approx(-1.0)


def test_hr_cannot_be_both_observed_and_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot also be a target"):
        MultimodalObservationBuilder(
            ScenarioDefinition("M1", (), ("HR",)), target_columns=("param_HR",)
        )
