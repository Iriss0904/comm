#!/usr/bin/env python3
"""Run the fixed-contract M0--M4 identifiability screen.

This is deliberately a deterministic held-out screen, not posterior
inference.  Its role is to establish whether the selected measurement
Scenario carries target information before spending compute on an NPE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


CONTINUOUS_TARGETS = (
    "param_Elv_max",
    "param_Erv_max",
    "param_scale_factor",
    "param_Rpulm_scale",
    "param_CQmi",
    "param_CQao",
    "param_CQtri",
    "param_CQpo",
    "param_HR",
)
LEAK_TARGETS = ("param_leak_mi", "param_leak_ao", "param_leak_ti", "param_leak_po")


def load_contract(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"cohort", "canonical_modalities", "scenarios", "targets"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Contract missing top-level keys: {sorted(missing)}")
    canonical_waveforms = set(config["canonical_modalities"]["waveform"]["channels"])
    canonical_scalars = set().union(
        *(set(config["canonical_modalities"][name]["fields"])
          for name in ("bedside", "echo", "right_heart"))
    )
    for scenario_id, scenario in config["scenarios"].items():
        unknown_waveforms = set(scenario["observed_waveforms"]) - canonical_waveforms
        unknown_scalars = set(scenario["observed_scalars"]) - canonical_scalars
        if unknown_waveforms or unknown_scalars:
            raise ValueError(
                f"{scenario_id}: fields outside canonical contract: "
                f"{sorted(unknown_waveforms | unknown_scalars)}"
            )
    return config


def build_waveform_cache(
    *, root: Path,
    case_ids: np.ndarray,
    channels: tuple[str, ...],
    cache_path: Path,
    points: int,
) -> np.ndarray:
    """Read canonical channels once and save a resumable cache.

    Reading 24k individual parquet files can exceed an interactive shell's
    wall-time limit.  A memmapped partial cache is checkpointed every 1,000
    cases, so re-running the same command resumes safely after interruption.
    """
    requested_ids = np.asarray(case_ids, dtype=str)
    if cache_path.exists():
        with np.load(cache_path) as cached:
            cached_ids = cached["case_ids"].astype(str)
            if np.array_equal(cached_ids, requested_ids) and tuple(cached["channels"].astype(str)) == channels:
                return cached["waveforms"].astype(np.float32, copy=False)
    partial_path = cache_path.with_name(cache_path.stem + ".partial.npy")
    progress_path = cache_path.with_name(cache_path.stem + ".progress.json")
    fingerprint = hashlib.sha256(
        ("|".join(requested_ids) + "::" + "|".join(channels) + f"::{points}").encode()
    ).hexdigest()
    start = 0
    if partial_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        expected_shape = [len(requested_ids), len(channels), points]
        if progress.get("fingerprint") != fingerprint or progress.get("shape") != expected_shape:
            raise ValueError(
                f"Partial waveform cache {partial_path} does not match the requested cohort/channels. "
                "Remove it explicitly before changing the contract."
            )
        values = np.load(partial_path, mmap_mode="r+")
        start = int(progress.get("completed_cases", 0))
    else:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        values = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=np.float32,
            shape=(len(requested_ids), len(channels), points),
        )
    for index in range(start, len(requested_ids)):
        case_id = requested_ids[index]
        path = root / "timeseries" / f"{case_id}_timeseries.parquet"
        frame = pd.read_parquet(path, columns=list(channels))
        raw = frame.to_numpy(dtype=np.float32).T
        source = np.arange(raw.shape[1], dtype=np.float32)
        destination = np.linspace(0, raw.shape[1] - 1, points, dtype=np.float32)
        for channel_index in range(len(channels)):
            values[index, channel_index] = np.interp(destination, source, raw[channel_index])
        if (index + 1) % 1000 == 0 or index + 1 == len(requested_ids):
            values.flush()
            progress_path.write_text(json.dumps({
                "fingerprint": fingerprint,
                "shape": [len(requested_ids), len(channels), points],
                "completed_cases": index + 1,
            }), encoding="utf-8")
            print(f"cached {index + 1}/{len(requested_ids)} waveforms", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        case_ids=requested_ids,
        channels=np.asarray(channels),
        waveforms=values,
    )
    del values
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    with np.load(cache_path) as cached:
        return cached["waveforms"].astype(np.float32, copy=False)


def feature_matrices(
    *,
    waveform: np.ndarray,
    scalars: pd.DataFrame,
    train_mask: np.ndarray,
    waveform_channels: tuple[str, ...],
    canonical_channels: tuple[str, ...],
    scalar_columns: tuple[str, ...],
    waveform_components: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return leakage-safe train/test feature matrices and a feature audit."""
    blocks: list[np.ndarray] = []
    audit = {"waveform_pca_components": 0, "scalar_features": len(scalar_columns)}
    if waveform_channels:
        indices = [canonical_channels.index(channel) for channel in waveform_channels]
        flat = waveform[:, indices, :].reshape(len(waveform), -1)
        scaler = StandardScaler().fit(flat[train_mask])
        standardized = scaler.transform(flat)
        n_components = min(waveform_components, standardized.shape[1], int(train_mask.sum()))
        # Randomized SVD is deterministic with the seed and avoids a prohibitively
        # expensive full decomposition of the 24k × waveform-feature matrix.
        pca = PCA(
            n_components=n_components, svd_solver="randomized", iterated_power=3, random_state=42
        ).fit(standardized[train_mask])
        blocks.append(pca.transform(standardized).astype(np.float32))
        audit["waveform_pca_components"] = n_components
    if scalar_columns:
        scalar_values = scalars.loc[:, list(scalar_columns)].to_numpy(dtype=np.float32)
        if not np.isfinite(scalar_values).all():
            raise ValueError("Visible scalar columns contain NaN or infinity.")
        blocks.append(scalar_values)
    if not blocks:
        raise ValueError("A scenario must have at least one visible feature.")
    return np.concatenate(blocks, axis=1), train_mask, audit


def load_or_build_feature_cache(
    *,
    cache_path: Path,
    case_ids: np.ndarray,
    waveform: np.ndarray,
    scalars: pd.DataFrame,
    train_mask: np.ndarray,
    waveform_channels: tuple[str, ...],
    canonical_channels: tuple[str, ...],
    scalar_columns: tuple[str, ...],
    waveform_components: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Cache one Scenario's train-fitted waveform embedding and scalar features."""
    signature = hashlib.sha256(
        ("|".join(case_ids.astype(str)) + "::" + "|".join(waveform_channels)
         + "::" + "|".join(scalar_columns) + f"::{waveform_components}").encode()
    ).hexdigest()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if cached["signature"].item() == signature:
                audit = json.loads(cached["audit_json"].item())
                return cached["features"].astype(np.float32, copy=False), audit
    features, _, audit = feature_matrices(
        waveform=waveform,
        scalars=scalars,
        train_mask=train_mask,
        waveform_channels=waveform_channels,
        canonical_channels=canonical_channels,
        scalar_columns=scalar_columns,
        waveform_components=waveform_components,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        signature=np.asarray(signature),
        audit_json=np.asarray(json.dumps(audit, sort_keys=True)),
        features=features.astype(np.float32),
    )
    return features, audit


def continuous_row(
    *, scenario: str, target: str, x: np.ndarray, y: np.ndarray, train_mask: np.ndarray, test_mask: np.ndarray
) -> dict[str, Any]:
    model = HistGradientBoostingRegressor(
        max_iter=160, learning_rate=0.07, max_leaf_nodes=24, l2_regularization=0.2, random_state=42
    ).fit(x[train_mask], y[train_mask])
    prediction = model.predict(x[test_mask])
    truth = y[test_mask]
    error = np.abs(prediction - truth)
    prior_iqr = float(np.subtract(*np.percentile(y[train_mask], [75, 25])))
    r2 = float(r2_score(truth, prediction))
    return {
        "scenario": scenario,
        "target": target.removeprefix("param_"),
        "task": "continuous",
        "status": "evaluated",
        "identifiability_score": max(0.0, r2),
        "r2": r2,
        "mae_over_train_iqr": float(error.mean() / max(prior_iqr, 1e-9)),
        "median_relative_error_percent": float(
            100 * np.median(error / np.maximum(np.abs(truth), 1e-9))
        ),
    }


def leak_rows(
    *, scenario: str, target: str, x: np.ndarray, y: np.ndarray, train_mask: np.ndarray, test_mask: np.ndarray
) -> list[dict[str, Any]]:
    presence = y > 0
    classifier = HistGradientBoostingClassifier(
        max_iter=140, learning_rate=0.07, max_leaf_nodes=24, l2_regularization=0.2, random_state=42
    ).fit(x[train_mask], presence[train_mask])
    probability = classifier.predict_proba(x[test_mask])[:, 1]
    test_presence = presence[test_mask]
    auc = float(roc_auc_score(test_presence, probability))
    rows: list[dict[str, Any]] = [{
        "scenario": scenario,
        "target": target.removeprefix("param_"),
        "task": "leak_presence",
        "status": "evaluated",
        # Maps chance-level AUC=0.5 to zero, so it can share the atlas colour scale with R².
        "identifiability_score": max(0.0, 2 * auc - 1),
        "roc_auc": auc,
        "average_precision": float(average_precision_score(test_presence, probability)),
        "brier_score": float(brier_score_loss(test_presence, probability)),
        "prevalence": float(test_presence.mean()),
    }]
    train_positive = train_mask & presence
    test_positive = test_mask & presence
    if train_positive.sum() < 20 or test_positive.sum() < 20:
        rows.append({
            "scenario": scenario,
            "target": target.removeprefix("param_"),
            "task": "leak_positive_severity",
            "status": "insufficient_positive_cases",
        })
        return rows
    # Severity has strictly positive support; log transform prevents large leaks
    # from dominating the hurdle's conditional regression loss.
    model = HistGradientBoostingRegressor(
        max_iter=160, learning_rate=0.07, max_leaf_nodes=20, l2_regularization=0.2, random_state=42
    ).fit(x[train_positive], np.log(y[train_positive]))
    prediction = np.exp(model.predict(x[test_positive]))
    truth = y[test_positive]
    error = np.abs(prediction - truth)
    prior_iqr = float(np.subtract(*np.percentile(y[train_positive], [75, 25])))
    rows.append({
        "scenario": scenario,
        "target": target.removeprefix("param_"),
        "task": "leak_positive_severity",
        "status": "evaluated",
        "positive_case_r2_log": float(r2_score(np.log(truth), np.log(np.maximum(prediction, 1e-12)))),
        "mae_over_positive_train_iqr": float(error.mean() / max(prior_iqr, 1e-9)),
        "positive_test_cases": int(test_positive.sum()),
    })
    return rows


def save_atlas(results: pd.DataFrame, scenarios: list[str], output: Path) -> None:
    atlas = results[results["task"].isin(("continuous", "leak_presence"))].copy()
    target_order = [target.removeprefix("param_") for target in (*CONTINUOUS_TARGETS, *LEAK_TARGETS)]
    matrix = atlas.pivot(index="target", columns="scenario", values="identifiability_score").reindex(
        index=target_order, columns=scenarios
    )
    fig, axis = plt.subplots(figsize=(10.5, 8.2), constrained_layout=True)
    image = axis.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    axis.set(
        title="Held-out identifiability atlas: M0–M4",
        xlabel="Measurement scenario",
        ylabel="Simulator parameter / task",
        xticks=np.arange(len(scenarios)), xticklabels=scenarios,
        yticks=np.arange(len(target_order)), yticklabels=target_order,
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            label = "input" if np.isnan(value) else f"{value:.2f}"
            axis.text(column, row, label, ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="R² (continuous) or 2×AUROC−1 (leak presence)")
    fig.text(
        0.5, -0.02,
        "HR is marked input where observed. Leak severity is reported separately, conditional on presence.",
        ha="center", fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def summarize_checkpoints(*, output: Path, scenario_ids: list[str]) -> pd.DataFrame:
    """Merge target checkpoints without recomputing waveform features or models."""
    paths = sorted(output.glob("M*_param_*_screen.parquet"))
    if not paths:
        raise ValueError(f"No target checkpoints found under {output}")
    results = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    results.to_parquet(output / "target_modality_screen.parquet", index=False)
    results.to_csv(output / "target_modality_screen.csv", index=False)
    save_atlas(results, scenario_ids, Path("sbi/reports/figures/multimodal_identifiability_atlas_v1.png"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("sbi/configs/multimodal_identifiability_v1.yaml"))
    parser.add_argument("--root", type=Path, default=Path("dataset_25k/clinical_batch_results_prior_25k"))
    parser.add_argument("--manifest", type=Path, default=Path("sbi/artifacts/25k/dataset_25k_manifest.parquet"))
    parser.add_argument("--output", type=Path, default=Path("sbi/artifacts/multimodal_v1"))
    parser.add_argument("--waveform-cache", type=Path, default=Path("sbi/artifacts/multimodal_v1/waveforms_3ch_128.npz"))
    parser.add_argument("--waveform-points", type=int, default=128)
    parser.add_argument("--waveform-components", type=int, default=24)
    parser.add_argument("--max-cases", type=int, default=0, help="Optional deterministic smoke-test cap.")
    parser.add_argument("--only-scenarios", nargs="+", help="Resume only these Scenario IDs.")
    parser.add_argument("--only-targets", nargs="+", help="Resume only these parameter column names.")
    parser.add_argument(
        "--summarize-only", action="store_true",
        help="Merge target checkpoints and regenerate the atlas without fitting models.",
    )
    args = parser.parse_args()
    contract = load_contract(args.config)
    all_scenario_ids = list(contract["scenarios"])
    if args.summarize_only:
        results = summarize_checkpoints(output=args.output, scenario_ids=all_scenario_ids)
        print(json.dumps({
            "status": "checkpoint summary",
            "rows": len(results),
            "scenarios_present": sorted(results["scenario"].unique().tolist()),
        }, indent=2))
        return
    manifest = pd.read_parquet(args.manifest)
    if "scenario_eligible" in manifest:
        manifest = manifest[manifest["scenario_eligible"].fillna(False)].copy()
    manifest = manifest.sort_values("case_id")
    cases = pd.read_csv(args.root / "cases.csv")
    data = manifest[["case_id", "split"]].merge(cases, on="case_id", validate="one_to_one")
    if args.max_cases:
        # Keep a deterministic, split-preserving smoke subset; full runs use all 24,633 rows.
        data = data.groupby("split", group_keys=False).head(args.max_cases).copy()
    data = data.sort_values("case_id").reset_index(drop=True)
    train_mask = data["split"].eq("train").to_numpy()
    test_mask = data["split"].eq("test").to_numpy()
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Both train and test rows are required.")
    waveform_channels = tuple(contract["canonical_modalities"]["waveform"]["channels"])
    waveform = build_waveform_cache(
        root=args.root, case_ids=data["case_id"].to_numpy(), channels=waveform_channels,
        cache_path=args.waveform_cache, points=args.waveform_points,
    )
    rows: list[dict[str, Any]] = []
    feature_audit: dict[str, dict[str, int]] = {}
    scenario_items = list(contract["scenarios"].items())
    if args.only_scenarios:
        requested = set(args.only_scenarios)
        unknown = requested - set(contract["scenarios"])
        if unknown:
            raise ValueError(f"Unknown Scenario IDs: {sorted(unknown)}")
        scenario_items = [item for item in scenario_items if item[0] in requested]
    allowed_targets = set(args.only_targets) if args.only_targets else set((*CONTINUOUS_TARGETS, *LEAK_TARGETS))
    unknown_targets = allowed_targets - set((*CONTINUOUS_TARGETS, *LEAK_TARGETS))
    if unknown_targets:
        raise ValueError(f"Unknown target columns: {sorted(unknown_targets)}")
    scenario_ids = [scenario_id for scenario_id, _ in scenario_items]
    for scenario_id, scenario in scenario_items:
        scenario_output = args.output / f"{scenario_id}_screen.parquet"
        visible_waveforms = tuple(scenario["observed_waveforms"])
        visible_scalars = tuple(scenario["observed_scalars"])
        x, audit = load_or_build_feature_cache(
            cache_path=args.output / f"{scenario_id}_features_{args.waveform_components}pc.npz",
            case_ids=data["case_id"].to_numpy(),
            waveform=waveform, scalars=data, train_mask=train_mask,
            waveform_channels=visible_waveforms, canonical_channels=waveform_channels,
            scalar_columns=visible_scalars, waveform_components=args.waveform_components,
        )
        feature_audit[scenario_id] = {**audit, "total_features": int(x.shape[1])}
        scenario_rows: list[dict[str, Any]] = []
        for target in CONTINUOUS_TARGETS:
            if target not in allowed_targets:
                continue
            target_output = args.output / f"{scenario_id}_{target}_screen.parquet"
            if target_output.exists():
                scenario_rows.extend(pd.read_parquet(target_output).to_dict("records"))
                continue
            if target == "param_HR" and "HR" in visible_scalars:
                target_rows = [{
                    "scenario": scenario_id, "target": "HR", "task": "continuous",
                    "status": "not_applicable_known_input", "identifiability_score": np.nan,
                }]
                pd.DataFrame(target_rows).to_parquet(target_output, index=False)
                scenario_rows.extend(target_rows)
                continue
            target_rows = [continuous_row(
                scenario=scenario_id, target=target, x=x,
                y=data[target].to_numpy(dtype=float), train_mask=train_mask, test_mask=test_mask,
            )]
            pd.DataFrame(target_rows).to_parquet(target_output, index=False)
            scenario_rows.extend(target_rows)
        for target in LEAK_TARGETS:
            if target not in allowed_targets:
                continue
            target_output = args.output / f"{scenario_id}_{target}_screen.parquet"
            if target_output.exists():
                scenario_rows.extend(pd.read_parquet(target_output).to_dict("records"))
                continue
            target_rows = leak_rows(
                scenario=scenario_id, target=target, x=x,
                y=data[target].to_numpy(dtype=float), train_mask=train_mask, test_mask=test_mask,
            )
            pd.DataFrame(target_rows).to_parquet(target_output, index=False)
            scenario_rows.extend(target_rows)
        pd.DataFrame(scenario_rows).to_parquet(scenario_output, index=False)
        rows.extend(scenario_rows)
        print(f"completed {scenario_id}: {x.shape[1]} feature columns", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    results = summarize_checkpoints(output=args.output, scenario_ids=all_scenario_ids)
    report = {
        "status": "deterministic held-out target/modality screen; not posterior inference",
        "contract": str(args.config),
        "cohort_cases": len(data),
        "split_counts": data["split"].value_counts().to_dict(),
        "feature_audit": feature_audit,
        "targets": {"continuous": list(CONTINUOUS_TARGETS), "leaks": list(LEAK_TARGETS)},
        "metrics": {
            "continuous": "held-out R², MAE / train IQR, relative error",
            "leak_presence": "AUROC, AUPRC, Brier; atlas score = max(0, 2*AUROC-1)",
            "leak_positive_severity": "log-space R² and MAE / positive-train IQR",
        },
        "interpretation_boundary": [
            "The screen selects target–scenario pairs; it is not a calibrated posterior result.",
            "HR is not evaluated as a target when it is an observed input.",
            "SBP/DBP and P_sas have a known simulator dependency; M2–M4 gains require that caveat in reports.",
        ],
    }
    (args.output / "screen_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
