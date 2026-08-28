#!/usr/bin/env python3
"""Library-based simulator parameter inversion benchmark.

Stage 5 starts with the scoped target theta = [scale_factor, Elv_max, HR].
This prototype does not rerun the MATLAB DAE. Instead, it uses the existing
simulated waveform library as a candidate bank and evaluates how well partial,
noisy observations recover the hidden simulator inputs.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

try:
    from generate_data.analysis.predict_pressure_from_partial_observations import (
        downsample_frame,
        integrate,
        resolve_path,
    )
except ModuleNotFoundError:  # Allows direct execution as generate_data/analysis/*.py
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from predict_pressure_from_partial_observations import (  # type: ignore
        downsample_frame,
        integrate,
        resolve_path,
    )


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_DATA_DIR = SCRIPT_DIR.parent
DEFAULT_BENCHMARK_ROOT = GENERATE_DATA_DIR / "partial_observation_benchmark"
THETA = ("scale_factor", "Elv_max", "HR")
PARAM_COLUMNS = {
    "scale_factor": "param_scale_factor",
    "Elv_max": "param_Elv_max",
    "HR": "param_HR",
}
FEATURE_COLUMNS = ("C_art_SVPP", "Rp_art_MAPflow", "wk_tau")


@dataclass
class CandidateCase:
    case_id: str
    theta: dict[str, float]
    metrics: dict[str, float]
    features: dict[str, float]
    t: np.ndarray
    p: np.ndarray
    q: np.ndarray


def finite_std(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return 1.0
    std = float(np.std(values))
    return std if std > 1e-9 else 1.0


def load_truth_frame(benchmark_root: Path, truth_path: object, n_points: int) -> pd.DataFrame:
    frame = pd.read_parquet(resolve_path(benchmark_root, truth_path))
    return downsample_frame(frame.sort_values("time"), n_points)


def build_case_reference(metadata: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "case_id",
        "truth_path",
        "split",
        "MAP",
        "PP",
        "CO",
        "SV_lv",
        "EF_lv",
        "param_scale_factor",
        "param_Elv_max",
        "param_HR",
    ]
    present = [col for col in keep_cols if col in metadata.columns]
    return metadata[present].drop_duplicates("case_id").reset_index(drop=True)


def load_feature_results(benchmark_root: Path, feature_csv: Path | None) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if feature_csv is None:
        feature_csv = benchmark_root / "windkessel_feature_estimation" / "windkessel_feature_estimation_results.csv"
    if not feature_csv.exists():
        return None, None
    features = pd.read_csv(feature_csv)
    features = features.copy()
    if {"reference_C_art_SVPP", "reference_Rp_art_MAPflow"}.issubset(features.columns):
        features["reference_wk_tau"] = features["reference_C_art_SVPP"] * features["reference_Rp_art_MAPflow"]
    ref_cols = ["case_id"] + [f"reference_{name}" for name in FEATURE_COLUMNS if f"reference_{name}" in features.columns]
    case_features = features[ref_cols].drop_duplicates("case_id").reset_index(drop=True)
    return features, case_features


def candidate_cases(
    benchmark_root: Path,
    metadata: pd.DataFrame,
    case_features: pd.DataFrame | None,
    n_points: int,
) -> list[CandidateCase]:
    reference = build_case_reference(metadata)
    train_cases = reference[reference["split"].eq("train")].copy()
    if case_features is not None:
        train_cases = train_cases.merge(case_features, on="case_id", how="left")

    candidates: list[CandidateCase] = []
    for _, row in train_cases.iterrows():
        truth = load_truth_frame(benchmark_root, row["truth_path"], n_points)
        t = truth["time"].to_numpy(dtype=float)
        p = truth["P_sas_true"].to_numpy(dtype=float)
        q = truth["Q_ao_true"].to_numpy(dtype=float)
        features = {
            name: float(row.get(f"reference_{name}", math.nan))
            for name in FEATURE_COLUMNS
        }
        metrics = {
            "MAP": float(row.get("MAP", math.nan)),
            "PP": float(row.get("PP", math.nan)),
            "CO": float(row.get("CO", math.nan)),
        }
        theta = {name: float(row[PARAM_COLUMNS[name]]) for name in THETA}
        candidates.append(CandidateCase(str(row["case_id"]), theta, metrics, features, t, p, q))
    if not candidates:
        raise ValueError("No train candidates available for inversion.")
    return candidates


def scenario_observations(benchmark_root: Path, row: pd.Series, n_points: int) -> dict[str, object]:
    observed = pd.read_parquet(resolve_path(benchmark_root, row["observed_path"]))
    truth = pd.read_parquet(resolve_path(benchmark_root, row["truth_path"]))
    frame = downsample_frame(truth.merge(observed, on="time", how="inner").sort_values("time"), n_points)
    t = frame["time"].to_numpy(dtype=float)
    q = frame["I_flow_proxy"].to_numpy(dtype=float)
    p_true = frame["P_sas_true"].to_numpy(dtype=float)
    anchors = frame["P_sas_anchor"].to_numpy(dtype=float)
    anchor_mask = frame["bp_anchor_mask"].to_numpy(dtype=bool) & np.isfinite(anchors)

    if anchor_mask.any():
        anchor_values = anchors[anchor_mask]
        obs_map = float(np.nanmean(anchor_values))
        obs_pp = float(np.nanmax(anchor_values) - np.nanmin(anchor_values))
    else:
        obs_map = math.nan
        obs_pp = math.nan
    mean_q = integrate(q, t) / max(float(t[-1] - t[0]), 1e-9)
    hr_obs = 60.0 / float(row["rr_seconds"]) if float(row.get("rr_seconds", math.nan)) > 0 else math.nan
    sv_proxy = mean_q * 60.0 / hr_obs if np.isfinite(hr_obs) and hr_obs > 0 else math.nan
    rp_obs = obs_map / mean_q if np.isfinite(obs_map) and np.isfinite(mean_q) and mean_q > 1e-9 else math.nan
    c_obs = sv_proxy / obs_pp if np.isfinite(sv_proxy) and np.isfinite(obs_pp) and obs_pp > 1e-9 else math.nan
    tau_obs = c_obs * rp_obs if np.isfinite(c_obs) and np.isfinite(rp_obs) else math.nan
    return {
        "t": t,
        "q": q,
        "p_true": p_true,
        "anchors": anchors,
        "anchor_mask": anchor_mask,
        "metrics": {
            "MAP": obs_map,
            "PP": obs_pp,
            "CO": mean_q * 60.0 / 1000.0,
        },
        "features": {
            "C_art_SVPP": c_obs,
            "Rp_art_MAPflow": rp_obs,
            "wk_tau": tau_obs,
        },
    }


def standardizers(candidates: list[CandidateCase]) -> dict[str, float]:
    scales: dict[str, float] = {}
    for metric in ("MAP", "PP", "CO"):
        scales[f"metric_{metric}"] = finite_std(np.array([c.metrics.get(metric, math.nan) for c in candidates]))
    for name in FEATURE_COLUMNS:
        scales[f"feature_{name}"] = finite_std(np.array([c.features.get(name, math.nan) for c in candidates]))
    for name in THETA:
        scales[f"theta_{name}"] = finite_std(np.array([c.theta[name] for c in candidates]))
    flow_values = np.concatenate([c.q for c in candidates])
    pressure_values = np.concatenate([c.p for c in candidates])
    scales["flow"] = finite_std(flow_values)
    scales["pressure"] = finite_std(pressure_values)
    return scales


def distance_components(
    obs: dict[str, object],
    candidate: CandidateCase,
    scales: dict[str, float],
) -> dict[str, float]:
    obs_metrics = obs["metrics"]
    scenario_features = obs["features"]
    metric_terms = []
    for metric in ("MAP", "PP", "CO"):
        observed = float(obs_metrics.get(metric, math.nan))
        expected = candidate.metrics.get(metric, math.nan)
        if np.isfinite(observed) and np.isfinite(expected):
            metric_terms.append(((observed - expected) / scales[f"metric_{metric}"]) ** 2)
    metric_distance = float(np.mean(metric_terms)) if metric_terms else math.inf

    q = obs["q"]
    p_true = obs["p_true"]
    anchors = obs["anchors"]
    anchor_mask = obs["anchor_mask"]
    flow_distance = float(np.mean(((q - candidate.q) / scales["flow"]) ** 2))
    if np.any(anchor_mask):
        anchor_distance = float(np.mean(((anchors[anchor_mask] - candidate.p[anchor_mask]) / scales["pressure"]) ** 2))
    else:
        anchor_distance = 0.0
    waveform_distance = 0.5 * flow_distance + 2.0 * anchor_distance

    feature_terms = []
    for name in FEATURE_COLUMNS:
        observed = scenario_features.get(name, math.nan)
        expected = candidate.features.get(name, math.nan)
        if np.isfinite(observed) and np.isfinite(expected):
            feature_terms.append(((observed - expected) / scales[f"feature_{name}"]) ** 2)
    feature_distance = float(np.mean(feature_terms)) if feature_terms else 0.0

    pressure_rmse_to_candidate = float(np.sqrt(np.mean((p_true - candidate.p) ** 2)))
    return {
        "metric": metric_distance,
        "waveform": waveform_distance,
        "feature": feature_distance,
        "candidate_pressure_rmse": pressure_rmse_to_candidate,
    }


def prior_distance(candidate: CandidateCase) -> float:
    scale_factor = max(float(candidate.theta["scale_factor"]), 1e-12)
    elv = float(candidate.theta["Elv_max"])
    hr = float(candidate.theta["HR"])
    terms = [
        ((math.log(scale_factor) - math.log(1.0)) / 0.27) ** 2,
        ((elv - 1.9) / 0.35) ** 2,
        ((hr - 72.0) / 10.5) ** 2,
    ]
    return float(np.mean(terms))


def objective_score(components: dict[str, float], objective: str, prior: float) -> float:
    if objective == "metric_only":
        return components["metric"]
    if objective == "waveform_only":
        return components["waveform"]
    if objective == "waveform_wk_features":
        return components["waveform"] + components["feature"]
    if objective == "waveform_wk_features_prior":
        return components["waveform"] + components["feature"] + 0.1 * prior
    raise ValueError(f"Unknown objective: {objective}")


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return math.nan
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cumulative = np.cumsum(w)
    cutoff = q * cumulative[-1]
    idx = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(v[min(idx, len(v) - 1)])


def estimate_theta(
    candidates: list[CandidateCase],
    scores: np.ndarray,
    top_k: int,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], str, float, float]:
    order = np.argsort(scores)
    chosen = order[: min(top_k, len(order))]
    chosen_scores = scores[chosen]
    best = candidates[int(chosen[0])]
    spread = float(np.median(chosen_scores) - np.min(chosen_scores))
    temperature = spread if spread > 1e-9 else 1.0
    weights = np.exp(-(chosen_scores - float(np.min(chosen_scores))) / temperature)
    weights = weights / max(float(weights.sum()), 1e-12)
    theta_hat = {}
    ci90 = {}
    for name in THETA:
        values = np.asarray([candidates[int(idx)].theta[name] for idx in chosen], dtype=float)
        theta_hat[name] = float(np.sum(values * weights))
        ci90[name] = (
            weighted_quantile(values, weights, 0.05),
            weighted_quantile(values, weights, 0.95),
        )
    ess = 1.0 / float(np.sum(weights**2)) if float(np.sum(weights**2)) > 0 else 0.0
    return theta_hat, ci90, best.case_id, float(scores[chosen[0]]), ess


def parameter_errors(theta_hat: dict[str, float], truth: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in THETA:
        true_value = float(truth[PARAM_COLUMNS[name]])
        estimate = float(theta_hat[name])
        out[f"theta_hat_{name}"] = estimate
        out[f"theta_true_{name}"] = true_value
        out[f"theta_abs_err_{name}"] = abs(estimate - true_value)
        out[f"theta_rel_err_pct_{name}"] = abs(estimate - true_value) / max(abs(true_value), 1e-9) * 100.0
    return out


def add_ci_columns(row: dict[str, object], ci90: dict[str, tuple[float, float]]) -> None:
    for name in THETA:
        lo, hi = ci90.get(name, (math.nan, math.nan))
        row[f"theta_ci90_lo_{name}"] = lo
        row[f"theta_ci90_hi_{name}"] = hi
        true_value = float(row[f"theta_true_{name}"]) if f"theta_true_{name}" in row else math.nan
        row[f"theta_in_ci90_{name}"] = bool(np.isfinite(true_value) and np.isfinite(lo) and np.isfinite(hi) and lo <= true_value <= hi)
        row[f"theta_ci90_width_{name}"] = hi - lo if np.isfinite(lo) and np.isfinite(hi) else math.nan


def run_parameter_inversion_benchmark(
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    output_dir: Path | None = None,
    metadata_csv: Path | None = None,
    feature_csv: Path | None = None,
    n_points: int = 300,
    top_k: int = 10,
    eval_splits: tuple[str, ...] = ("validation", "test"),
    max_scenarios: int | None = None,
) -> pd.DataFrame:
    benchmark_root = benchmark_root.resolve()
    metadata_csv = metadata_csv.resolve() if metadata_csv else benchmark_root / "metadata.csv"
    if output_dir is None:
        output_dir = benchmark_root / "parameter_inversion"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_csv)
    feature_results, case_features = load_feature_results(benchmark_root, feature_csv)
    candidates = candidate_cases(benchmark_root, metadata, case_features, n_points=n_points)
    scales = standardizers(candidates)

    eval_rows = metadata[metadata["split"].isin(eval_splits)].copy()
    if max_scenarios is not None:
        eval_rows = eval_rows.head(max_scenarios)

    objectives = ("metric_only", "waveform_only", "waveform_wk_features", "waveform_wk_features_prior")
    rows: list[dict[str, object]] = []
    priors = np.array([prior_distance(candidate) for candidate in candidates], dtype=float)

    for _, meta in eval_rows.iterrows():
        obs = scenario_observations(benchmark_root, meta, n_points=n_points)
        components = [distance_components(obs, candidate, scales) for candidate in candidates]
        for objective in objectives:
            scores = np.array(
                [objective_score(comp, objective, prior) for comp, prior in zip(components, priors)],
                dtype=float,
            )
            best_idx = int(np.argmin(scores))
            theta_hat, ci90, best_case_id, best_score, ess = estimate_theta(candidates, scores, top_k=top_k)
            row: dict[str, object] = {
                "scenario_id": meta["scenario_id"],
                "case_id": meta["case_id"],
                "split": meta["split"],
                "snr_db": meta["snr_db"],
                "bp_label_fraction": meta["bp_label_fraction"],
                "objective": objective,
                "best_candidate_case_id": best_case_id,
                "best_score": best_score,
                "posterior_ess": ess,
                "best_candidate_pressure_rmse": components[best_idx]["candidate_pressure_rmse"],
                "top_k": top_k,
                "n_points": n_points,
            }
            row.update(parameter_errors(theta_hat, meta))
            add_ci_columns(row, ci90)
            rows.append(row)

    results = pd.DataFrame(rows)
    summary = summarize_results(results)
    results.to_csv(output_dir / "parameter_inversion_results.csv", index=False)
    summary.to_csv(output_dir / "parameter_inversion_summary.csv", index=False)
    write_report(output_dir / "parameter_inversion_report.md", results, summary, benchmark_root, output_dir)
    plot_summary(summary, output_dir / "parameter_inversion_errors.png")
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    rows = []
    grouped = results.groupby(["objective", "snr_db", "bp_label_fraction"], dropna=False)
    metrics = [f"theta_rel_err_pct_{name}" for name in THETA] + [
        "theta_abs_err_HR",
        "best_candidate_pressure_rmse",
        "posterior_ess",
    ]
    for keys, group in grouped:
        objective, snr_db, bp_fraction = keys
        row = {"objective": objective, "snr_db": snr_db, "bp_label_fraction": bp_fraction, "n": len(group)}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
        for name in THETA:
            coverage = pd.to_numeric(group[f"theta_in_ci90_{name}"], errors="coerce")
            width = pd.to_numeric(group[f"theta_ci90_width_{name}"], errors="coerce")
            row[f"theta_ci90_coverage_{name}"] = float(coverage.mean())
            row[f"theta_ci90_width_{name}_median"] = float(width.median())
        rows.append(row)
    return pd.DataFrame(rows)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out_path: Path, results: pd.DataFrame, summary: pd.DataFrame, benchmark_root: Path, output_dir: Path) -> None:
    lines = [
        "# Simulator Parameter Inversion Benchmark",
        "",
        "## Summary",
        "",
        f"- Benchmark root: `{benchmark_root}`",
        f"- Output directory: `{output_dir}`",
        f"- Scenario-objective rows: {len(results):,}",
        "- Target theta: `scale_factor`, `Elv_max`, `HR`.",
        "",
        "## Interpretation Guardrail",
        "",
        "This is a library-based inversion benchmark over existing simulated cases. It does not rerun the MATLAB DAE and does not claim recovery of fixed vascular compliance. Train cases are used as candidates; validation/test scenarios are evaluated to avoid same-case leakage.",
        "",
        "## Grouped Metrics",
        "",
        dataframe_to_markdown(summary),
    ]
    out_path.write_text("\n".join(lines) + "\n")


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    if plt is None or summary.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, name in zip(axes, THETA):
        metric = f"theta_rel_err_pct_{name}_median"
        for objective, group in summary.groupby("objective"):
            collapsed = group.groupby("snr_db")[metric].mean().sort_index()
            ax.plot(collapsed.index, collapsed.values, marker="o", label=objective)
        ax.set_title(name)
        ax.set_xlabel("flow SNR (dB)")
        ax.set_ylabel("median relative error (%)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--feature-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-points", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--eval-splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--max-scenarios", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_parameter_inversion_benchmark(
        benchmark_root=args.benchmark_root,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        feature_csv=args.feature_csv,
        n_points=args.n_points,
        top_k=args.top_k,
        eval_splits=tuple(args.eval_splits),
        max_scenarios=args.max_scenarios,
    )
    output_dir = args.output_dir or (args.benchmark_root / "parameter_inversion")
    print("Parameter inversion complete")
    print(f"  rows:   {len(results):,}")
    print(f"  output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
