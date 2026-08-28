#!/usr/bin/env python3
"""Fit pre-registered v2 leak calibrators using only the calibration split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
import torch.nn.functional as functional
import yaml

from sbi.data.joint13_tensor_data import load_joint13_tensors
from sbi.models.mixed_joint_npe import StructuredMixedJointNPE


def _ece(y: np.ndarray, p: np.ndarray) -> float:
    result = 0.0
    for lower, upper in zip(np.linspace(0, .9, 10), np.linspace(.1, 1, 10)):
        selected = (p >= lower) & (p <= upper if upper == 1 else p < upper)
        if selected.any():
            result += selected.mean() * abs(y[selected].mean() - p[selected].mean())
    return float(result)


def _load(path: Path, device: torch.device) -> StructuredMixedJointNPE:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = StructuredMixedJointNPE(
        leak_transform_mean=torch.as_tensor(checkpoint["leak_transform_mean"]),
        leak_transform_std=torch.as_tensor(checkpoint["leak_transform_std"]),
        leak_positive_min=torch.as_tensor(checkpoint["leak_positive_min"]),
        leak_upper=torch.as_tensor(checkpoint["prior_max"])[9:],
        **checkpoint["model_config"],
    )
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _outputs(model: StructuredMixedJointNPE, data, indices, scenario_index, device):
    output_logits, output_location, output_scale = [], [], []
    with torch.no_grad():
        for start in range(0, len(indices), 512):
            subset = indices[start:start + 512]
            observation = data.observation_batch(subset, np.full(len(subset), scenario_index))
            values = [torch.from_numpy(array).to(device) for array in (
                data.core_targets[subset], data.physical_targets[subset, 9:], *observation
            )]
            output_logits.append(model.presence_logits(*values).cpu().numpy())
            location, scale = model.severity_parameters(*values)
            output_location.append(location.cpu().numpy())
            output_scale.append(scale.cpu().numpy())
    return np.concatenate(output_logits), np.concatenate(output_location), np.concatenate(output_scale)


def _temperature(logits: np.ndarray, target: np.ndarray) -> float:
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    target_t = torch.as_tensor(target, dtype=torch.float32)
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=.2, max_iter=80, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = functional.binary_cross_entropy_with_logits(logits_t / log_temperature.exp(), target_t)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(.05, 20))


def _inverse_severity(value: np.ndarray, lower: float, upper: float, mean: float, std: float) -> np.ndarray:
    return lower + (upper - lower) / (1 + np.exp(-(value * std + mean)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("sbi/configs/joint13_npe_v2.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = Path(config["artifacts"]); output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_joint13_tensors(args.config)
    calibration = data.split_indices("calibration")
    levels = [float(value) for value in config["calibration"]["coverage_levels"]]
    normal = NormalDist()
    for seed in config["training"]["seeds"]:
        model = _load(output / "checkpoints" / f"seed_{seed}.pt", device)
        temperature_rows = []
        severity_pool = [[] for _ in range(4)]
        for scenario_index, scenario in enumerate(data.scenario_ids):
            logits, locations, scales = _outputs(model, data, calibration, scenario_index, device)
            truth = data.physical_targets[calibration, 9:]
            for leak_index, target in enumerate(data.target_names[9:]):
                y = (truth[:, leak_index] > 0).astype(np.float32)
                temp = _temperature(logits[:, leak_index], y)
                raw = 1 / (1 + np.exp(-logits[:, leak_index]))
                calibrated = 1 / (1 + np.exp(-(logits[:, leak_index] / temp)))
                temperature_rows.append({
                    "scenario": scenario, "target": target, "temperature": temp,
                    "prevalence": float(y.mean()),
                    "raw_brier": float(np.mean((raw - y) ** 2)),
                    "temperature_brier": float(np.mean((calibrated - y) ** 2)),
                    "raw_ece_10bin": _ece(y, raw), "temperature_ece_10bin": _ece(y, calibrated),
                })
                positive = y.astype(bool)
                if positive.any():
                    severity_pool[leak_index].append((
                        truth[positive, leak_index], locations[positive, leak_index], scales[positive, leak_index]
                    ))
        severity = {}
        for leak_index, target in enumerate(data.target_names[9:]):
            truth, loc, scale = (np.concatenate([part[index] for part in severity_pool[leak_index]]) for index in range(3))
            median = _inverse_severity(loc, data.leak_positive_min[leak_index], data.prior_max[9 + leak_index],
                                       data.leak_transform_mean[leak_index], data.leak_transform_std[leak_index])
            result = {"pooled_calibration_positive_cases": int(len(truth)), "levels": {}}
            for level in levels:
                z = normal.inv_cdf((1 + level) / 2)
                lower = _inverse_severity(loc - z * scale, data.leak_positive_min[leak_index], data.prior_max[9 + leak_index],
                                          data.leak_transform_mean[leak_index], data.leak_transform_std[leak_index])
                upper = _inverse_severity(loc + z * scale, data.leak_positive_min[leak_index], data.prior_max[9 + leak_index],
                                          data.leak_transform_mean[leak_index], data.leak_transform_std[leak_index])
                ratio = np.abs(truth - median) / np.maximum((upper - lower) / 2, 1e-9)
                factor = float(np.quantile(ratio, level, method="higher"))
                result["levels"][str(level)] = {
                    "interval_scale": factor,
                    "raw_coverage": float(((truth >= lower) & (truth <= upper)).mean()),
                }
            severity[target] = result
        result = {
            "seed": int(seed), "fit_split": "calibration", "test_or_final_holdout_used": False,
            "presence_temperature": temperature_rows,
            "severity_interval_calibration": severity,
            "pooling_rule": "all five scenarios pooled per leak before final holdout",
        }
        calibration_dir = output / "calibration"; calibration_dir.mkdir(parents=True, exist_ok=True)
        (calibration_dir / f"seed_{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"calibrated seed {seed}", flush=True)


if __name__ == "__main__":
    main()
