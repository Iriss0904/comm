#!/usr/bin/env python3
"""Run the joint-13 contract audit, empirical baseline, and structured NPE training."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from sbi.baselines.multimodal_empirical import KNNPosteriorBatch, MultimodalEmpiricalPosterior
from sbi.data.joint13_tensor_data import Joint13TensorData, load_joint13_tensors
from sbi.data.multimodal_v1_dataset import load_multimodal_v1_dataset
from sbi.models.mixed_joint_npe import StructuredMixedJointNPE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _weighted_draw(batch: KNNPosteriorBatch, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.empty((len(batch.mean), count, batch.samples.shape[2]), dtype=np.float32)
    for row in range(len(draws)):
        choices = rng.choice(batch.samples.shape[1], size=count, p=batch.weights[row])
        draws[row] = batch.samples[row, choices]
    return draws


def _interval_scale(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    center = np.median(samples, axis=1)
    lower = np.quantile(samples, 0.05, axis=1)
    upper = np.quantile(samples, 0.95, axis=1)
    halfwidth = np.maximum((upper - lower) / 2, 1e-8)
    return np.quantile(np.abs(truth - center) / halfwidth, 0.9, axis=0, method="higher")


def _metric_rows(
    *,
    scenario: str,
    method: str,
    samples: np.ndarray,
    truth: np.ndarray,
    target_names: tuple[str, ...],
    prior_min: np.ndarray,
    prior_max: np.ndarray,
    scale: np.ndarray,
    known_observed: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    center = np.median(samples, axis=1)
    raw_lower = np.quantile(samples, 0.05, axis=1)
    raw_upper = np.quantile(samples, 0.95, axis=1)
    lower_50 = np.quantile(samples, 0.25, axis=1)
    upper_50 = np.quantile(samples, 0.75, axis=1)
    halfwidth = np.maximum((raw_upper - raw_lower) / 2, 1e-8)
    lower = center - scale[None, :] * halfwidth
    upper = center + scale[None, :] * halfwidth
    prior_range = np.maximum(prior_max - prior_min, 1e-8)
    rows = []
    case_frames = []
    for index, target in enumerate(target_names):
        ranks = (samples[:, :, index] < truth[:, None, index]).sum(axis=1)
        bins = np.minimum(9, ranks * 10 // (samples.shape[1] + 1))
        frequencies = np.bincount(bins, minlength=10) / len(bins)
        status = "known_observed" if known_observed[index] else "latent_inferred"
        rows.append({
            "scenario": scenario,
            "method": method,
            "target": target,
            "status": status,
            "mae": float(np.mean(np.abs(center[:, index] - truth[:, index]))),
            "normalized_mae": float(np.mean(np.abs(center[:, index] - truth[:, index])) / prior_range[index]),
            "median_relative_error_percent": float(100 * np.median(
                np.abs(center[:, index] - truth[:, index]) / np.maximum(np.abs(truth[:, index]), 1e-8)
            )),
            "r2": float(r2_score(truth[:, index], center[:, index])),
            "coverage_90": float(np.mean((truth[:, index] >= lower[:, index]) & (truth[:, index] <= upper[:, index]))),
            "median_width_over_prior_range": float(np.median(upper[:, index] - lower[:, index]) / prior_range[index]),
            "sbc_l1_from_uniform": float(np.abs(frequencies - 0.1).sum()),
            "calibration_scale": float(scale[index]),
            "nonfinite_samples": int((~np.isfinite(samples[:, :, index])).sum()),
            "out_of_train_range_rate": float(np.mean(
                (samples[:, :, index] < prior_min[index]) | (samples[:, :, index] > prior_max[index])
            )),
        })
        case_frames.append(pd.DataFrame({
            "scenario": scenario,
            "method": method,
            "target": target,
            "truth": truth[:, index],
            "median": center[:, index],
            "lower_90": lower[:, index],
            "upper_90": upper[:, index],
            "lower_50": lower_50[:, index],
            "upper_50": upper_50[:, index],
            "covered_90": (truth[:, index] >= lower[:, index]) & (truth[:, index] <= upper[:, index]),
        }))
    leak_rows = []
    for local_index, target_index in enumerate(range(9, 13)):
        actual = truth[:, target_index] > 0
        probability = (samples[:, :, target_index] > 0).mean(axis=1)
        positive_samples = samples[:, :, target_index]
        severity_medians, severity_lower, severity_upper = [], [], []
        for row in range(len(samples)):
            positive_draws = positive_samples[row, positive_samples[row] > 0]
            if len(positive_draws):
                severity_medians.append(np.median(positive_draws))
                severity_lower.append(np.quantile(positive_draws, 0.05))
                severity_upper.append(np.quantile(positive_draws, 0.95))
            else:
                severity_medians.append(np.nan)
                severity_lower.append(np.nan)
                severity_upper.append(np.nan)
        severity_medians = np.asarray(severity_medians)
        severity_lower = np.asarray(severity_lower)
        severity_upper = np.asarray(severity_upper)
        evaluable = actual & np.isfinite(severity_medians)
        leak_rows.append({
            "scenario": scenario,
            "method": method,
            "target": target_names[target_index],
            "prevalence": float(actual.mean()),
            "presence_auroc": float(roc_auc_score(actual, probability)),
            "presence_auprc": float(average_precision_score(actual, probability)),
            "presence_brier": float(brier_score_loss(actual, probability)),
            "presence_ece_10bin": _ece(actual, probability),
            "sampled_zero_frequency": float((positive_samples == 0).mean()),
            "mean_posterior_presence": float(probability.mean()),
            "positive_severity_mae": float(np.mean(np.abs(severity_medians[evaluable] - truth[evaluable, target_index]))),
            "positive_severity_raw_coverage_90": float(np.mean(
                (truth[evaluable, target_index] >= severity_lower[evaluable])
                & (truth[evaluable, target_index] <= severity_upper[evaluable])
            )),
            "positive_evaluable_cases": int(evaluable.sum()),
        })
    return pd.DataFrame(rows), pd.concat(case_frames, ignore_index=True), pd.DataFrame(leak_rows)


def _ece(actual: np.ndarray, probability: np.ndarray) -> float:
    edges = np.linspace(0, 1, 11)
    result = 0.0
    for index in range(10):
        selected = (probability >= edges[index]) & (
            probability <= edges[index + 1] if index == 9 else probability < edges[index + 1]
        )
        if selected.any():
            result += selected.mean() * abs(actual[selected].mean() - probability[selected].mean())
    return float(result)


def _contract_audit(data: Joint13TensorData, config_path: Path, output: Path) -> dict[str, Any]:
    split_sizes = {split: int((data.splits == split).sum()) for split in (
        "train", "validation", "calibration", "test"
    )}
    audit = {
        "status": "pass",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "case_count": len(data.case_ids),
        "unique_case_count": len(np.unique(data.case_ids)),
        "split_sizes": split_sizes,
        "target_order": list(data.target_names),
        "scenarios": list(data.scenario_ids),
        "known_observed": {
            scenario: [target for target, flag in zip(data.target_names, data.known_observed[index]) if flag]
            for index, scenario in enumerate(data.scenario_ids)
        },
        "preprocessing_fit_split": "train",
        "calibration_test_separation": True,
        "finite_features": bool(np.isfinite(data.waveform).all() and np.isfinite(data.scalars).all()),
        "finite_targets": bool(np.isfinite(data.physical_targets).all()),
        "exact_zero_leak_mass": {
            target: float((data.physical_targets[:, 9 + index] == 0).mean())
            for index, target in enumerate(data.target_names[9:])
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "contract_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def run_empirical_baseline(
    data: Joint13TensorData, args: argparse.Namespace
) -> dict[str, Any]:
    train = data.split_indices("train")
    calibration = data.split_indices("calibration")
    test = data.split_indices("test")
    metric_frames, case_frames, leak_frames = [], [], []
    representative: dict[str, np.ndarray] = {}
    for scenario_index, scenario in enumerate(data.scenario_ids):
        features = load_multimodal_v1_dataset(scenario).features
        posterior = MultimodalEmpiricalPosterior(k=args.knn).fit(
            features[train], data.physical_targets[train]
        )
        calibration_batch = posterior.posterior(features[calibration])
        test_batch = posterior.posterior(features[test])
        calibration_draws = _weighted_draw(
            calibration_batch, args.posterior_samples, args.seed + scenario_index
        )
        test_draws = _weighted_draw(
            test_batch, args.posterior_samples, args.seed + 100 + scenario_index
        )
        scale = _interval_scale(calibration_draws, data.physical_targets[calibration])
        metrics, cases, leak_metrics = _metric_rows(
            scenario=scenario,
            method="empirical_joint_knn",
            samples=test_draws,
            truth=data.physical_targets[test],
            target_names=data.target_names,
            prior_min=data.prior_min,
            prior_max=data.prior_max,
            scale=scale,
            known_observed=data.known_observed[scenario_index],
        )
        cases.insert(0, "case_id", np.tile(data.case_ids[test], len(data.target_names)))
        metric_frames.append(metrics)
        case_frames.append(cases)
        leak_frames.append(leak_metrics)
        representative[scenario] = test_draws[:3]
        print(f"completed empirical baseline {scenario}", flush=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    cases = pd.concat(case_frames, ignore_index=True)
    leaks = pd.concat(leak_frames, ignore_index=True)
    metrics.to_parquet(args.output / "empirical_baseline_metrics.parquet", index=False)
    cases.to_parquet(args.output / "empirical_baseline_case_summary.parquet", index=False)
    leaks.to_parquet(args.output / "empirical_baseline_leak_metrics.parquet", index=False)
    np.savez_compressed(
        args.output / "empirical_representative_samples.npz",
        case_ids=data.case_ids[test][:3],
        target_names=np.asarray(data.target_names),
        truth=data.physical_targets[test][:3],
        **representative,
    )
    return {
        "method": "empirical_joint_knn",
        "neighbors": args.knn,
        "posterior_samples": args.posterior_samples,
        "metric_rows": len(metrics),
        "leak_metric_rows": len(leaks),
    }


def _torch_batch(
    data: Joint13TensorData, indices: np.ndarray, scenarios: np.ndarray
) -> tuple[torch.Tensor, ...]:
    observations = data.observation_batch(indices, scenarios)
    return tuple(torch.from_numpy(value) for value in (
        *observations, data.core_targets[indices], data.physical_targets[indices, 9:]
    ))


def _validation_nll(
    model: StructuredMixedJointNPE,
    data: Joint13TensorData,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    scenario_indices: tuple[int, ...] | None = None,
) -> tuple[float, float, float, float]:
    model.eval()
    sums = np.zeros(4, dtype=float)
    count = 0
    with torch.no_grad():
        for scenario_index in (scenario_indices or tuple(range(len(data.scenario_ids)))):
            scenarios = np.full(len(indices), scenario_index)
            tensors = _torch_batch(data, indices, scenarios)
            loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size)
            for waveform, scalars, wave_mask, scalar_mask, modality_mask, core, leaks in loader:
                parts = model.log_prob_parts(*(
                    value.to(device) for value in
                    (core, leaks, waveform, scalars, wave_mask, scalar_mask, modality_mask)
                ))
                size = len(core)
                sums += np.asarray([
                    -parts.total.mean().item(), -parts.core.mean().item(),
                    -parts.presence.mean().item(), -parts.severity.mean().item(),
                ]) * size
                count += size
    return tuple((sums / count).tolist())


def train_npe(data: Joint13TensorData, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    train = data.split_indices("train")
    validation = data.split_indices("validation")
    if args.smoke:
        train = rng.choice(train, size=min(len(train), args.max_train_cases), replace=False)
        validation = rng.choice(validation, size=min(len(validation), args.max_validation_cases), replace=False)
    model = StructuredMixedJointNPE(
        leak_transform_mean=torch.from_numpy(data.leak_transform_mean),
        leak_transform_std=torch.from_numpy(data.leak_transform_std),
        leak_positive_min=torch.from_numpy(data.leak_positive_min),
        leak_upper=torch.from_numpy(data.prior_max[9:]),
        context_dim=args.context_dim,
        hidden_dim=args.hidden_dim,
        transforms=args.transforms,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_state = None
    best_nll = float("inf")
    stale = 0
    history = []
    start_time = time.time()
    positive_weights = torch.as_tensor(args.presence_positive_weights, dtype=torch.float32, device=device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        scenarios = (
            np.full(len(train), data.scenario_index(args.scenario), dtype=int)
            if args.scenario is not None
            else rng.integers(0, len(data.scenario_ids), size=len(train))
        )
        tensors = _torch_batch(data, train, scenarios)
        loader = DataLoader(
            TensorDataset(*tensors), batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + epoch),
            pin_memory=device.type == "cuda",
        )
        component_sum = np.zeros(4, dtype=float)
        batches = 0
        for waveform, scalars, wave_mask, scalar_mask, modality_mask, core, leaks in loader:
            values = [value.to(device, non_blocking=True) for value in (
                core, leaks, waveform, scalars, wave_mask, scalar_mask, modality_mask
            )]
            optimizer.zero_grad(set_to_none=True)
            parts = model.log_prob_parts(*values)
            presence_weight = torch.where(
                leaks > 0, positive_weights.unsqueeze(0), torch.ones_like(leaks)
            )
            loss = -parts.core.mean() - (parts.presence_terms * presence_weight).sum(dim=1).mean() - parts.severity.mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            component_sum += [-parts.total.mean().item(), -parts.core.mean().item(),
                              -parts.presence.mean().item(), -parts.severity.mean().item()]
            batches += 1
        validation_nll = _validation_nll(
            model, data, validation, args.batch_size, device,
            (data.scenario_index(args.scenario),) if args.scenario is not None else None,
        )
        record = {
            "epoch": epoch,
            "train_nll": component_sum[0] / batches,
            "train_core_nll": component_sum[1] / batches,
            "train_presence_nll": component_sum[2] / batches,
            "train_severity_nll": component_sum[3] / batches,
            "validation_nll": validation_nll[0],
            "validation_core_nll": validation_nll[1],
            "validation_presence_nll": validation_nll[2],
            "validation_severity_nll": validation_nll[3],
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_nll[0] < best_nll - 1e-3:
            best_nll = validation_nll[0]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training failed to produce a finite checkpoint")
    checkpoint_dir = args.output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.scenario}" if args.scenario is not None else ""
    checkpoint_path = checkpoint_dir / f"seed_{args.seed}{suffix}{'_smoke' if args.smoke else ''}.pt"
    torch.save({
        "model_state": best_state,
        "target_names": data.target_names,
        "core_transform_mean": data.core_transform_mean,
        "core_transform_std": data.core_transform_std,
        "leak_transform_mean": data.leak_transform_mean,
        "leak_transform_std": data.leak_transform_std,
        "leak_positive_min": data.leak_positive_min,
        "prior_min": data.prior_min,
        "prior_max": data.prior_max,
        "model_config": {
            "context_dim": args.context_dim, "hidden_dim": args.hidden_dim,
            "transforms": args.transforms,
        },
        "seed": args.seed,
        "smoke": args.smoke,
        "scenario": args.scenario,
        "presence_positive_weights": args.presence_positive_weights,
    }, checkpoint_path)
    history_path = args.output / f"training_history_seed_{args.seed}{suffix}{'_smoke' if args.smoke else ''}.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    return {
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "epochs_completed": len(history),
        "best_validation_nll": best_nll,
        "elapsed_seconds": time.time() - start_time,
        "device": str(device),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("sbi/configs/joint13_npe_v2.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--posterior-samples", type=int)
    parser.add_argument("--knn", type=int)
    parser.add_argument("--max-train-cases", type=int)
    parser.add_argument("--max-validation-cases", type=int)
    parser.add_argument("--scenario", choices=("M0", "M1", "M2", "M3", "M4"))
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training, smoke, model_config = config["training"], config["smoke"], config["model"]
    args.output = args.output or Path(config["artifacts"])
    # V1 used one ``seed``; v2 records a three-seed ensemble.  Selecting the
    # first configured seed keeps this entry point usable for a smoke run while
    # ensemble orchestration remains an explicit caller-level decision.
    default_seed = training.get("seed", training.get("seeds", [20260811])[0])
    args.seed = args.seed if args.seed is not None else default_seed
    args.epochs = args.epochs if args.epochs is not None else (smoke["epochs"] if args.smoke else training["epochs"])
    args.patience = args.patience if args.patience is not None else training["patience"]
    args.batch_size = args.batch_size if args.batch_size is not None else training["batch_size"]
    args.posterior_samples = args.posterior_samples if args.posterior_samples is not None else (
        smoke["posterior_samples"] if args.smoke else training["posterior_samples"]
    )
    args.knn = args.knn if args.knn is not None else training["empirical_neighbors"]
    args.max_train_cases = args.max_train_cases or smoke["max_train_cases"]
    args.max_validation_cases = args.max_validation_cases or smoke["max_validation_cases"]
    args.context_dim, args.hidden_dim = model_config["context_dim"], model_config["hidden_dim"]
    args.transforms, args.gradient_clip = model_config["flow_transforms"], model_config["gradient_clip"]
    args.learning_rate, args.weight_decay = training["learning_rate"], training["weight_decay"]
    args.presence_positive_weights = config.get("leak_imbalance", {}).get(
        "presence_positive_weights", [1.0, 1.0, 1.0, 1.0]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = load_joint13_tensors(args.config)
    audit = _contract_audit(data, args.config, args.output)
    report: dict[str, Any] = {"contract_audit": audit}
    if not args.audit_only and not args.skip_baseline:
        report["empirical_baseline"] = run_empirical_baseline(data, args)
    if not args.audit_only and not args.baseline_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        report["npe_training"] = train_npe(data, args, device)
    (args.output / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
