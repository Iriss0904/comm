#!/usr/bin/env python3
"""No-NN Windkessel feature estimation benchmark.

This is a lower-bound experiment: it uses dense truth pressure from the
simulator benchmark and noisy observed flow to compare point shortcuts against
full-waveform 2E residual fitting. It does not claim simulator-parameter
inversion or WPINN pressure prediction.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_DATA_DIR = SCRIPT_DIR.parent
DEFAULT_BENCHMARK_ROOT = GENERATE_DATA_DIR / "partial_observation_benchmark"
FEATURES = ("C_art_SVPP", "Rp_art_MAPflow", "Zc_art_dPdQ")


def integrate(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def resolve_path(root: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones_like(arrays[0], dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def normalize_rmse(rmse: float, q: np.ndarray) -> float:
    scale = float(np.sqrt(np.mean(q**2)))
    if not np.isfinite(rmse) or not np.isfinite(scale) or scale <= 1e-9:
        return math.nan
    return rmse / scale


def residual_2e_with_time(t: np.ndarray, p: np.ndarray, q: np.ndarray, c_art: float, rp: float) -> tuple[float, float]:
    if not np.isfinite(c_art) or not np.isfinite(rp) or rp <= 0:
        return math.nan, math.nan
    dpdt = np.gradient(p, t)
    residual = p / rp + c_art * dpdt - q
    rmse = float(np.sqrt(np.mean(residual**2)))
    return rmse, normalize_rmse(rmse, q)


def feature_estimates(
    t: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    v: np.ndarray | None = None,
    n_beats: int | float | None = None,
) -> dict[str, float]:
    mask = finite_mask(t, p, q)
    if v is not None:
        mask &= np.isfinite(v)
    t = t[mask]
    p = p[mask]
    q = q[mask]
    v = v[mask] if v is not None else None
    if len(t) < 5 or t[-1] <= t[0]:
        return empty_features()

    duration = float(t[-1] - t[0])
    pp = float(np.max(p) - np.min(p))
    map_val = integrate(p, t) / duration
    mean_q = integrate(q, t) / duration

    if v is not None and len(v):
        sv = float(np.max(v) - np.min(v))
    elif n_beats is not None and float(n_beats) > 0:
        sv = integrate(q, t) / float(n_beats)
    else:
        sv = math.nan

    c_art = sv / pp if np.isfinite(sv) and pp > 1e-9 else math.nan
    rp = map_val / mean_q if mean_q > 1e-9 else math.nan

    dpdt = np.gradient(p, t)
    dqdt = np.gradient(q, t)
    max_dqdt = float(np.max(np.abs(dqdt)))
    zc = float(np.max(np.abs(dpdt)) / max_dqdt) if max_dqdt > 1e-9 else math.nan
    r2_rmse, r2_nrmse = residual_2e_with_time(t, p, q, c_art, rp)

    return {
        "C_art_SVPP": c_art,
        "Rp_art_MAPflow": rp,
        "Zc_art_dPdQ": zc,
        "WK2E_resid_rmse": r2_rmse,
        "WK2E_resid_nrmse": r2_nrmse,
        "SV_est": sv,
        "MAP": map_val,
        "PP": pp,
        "mean_Q": mean_q,
    }


def empty_features() -> dict[str, float]:
    return {
        "C_art_SVPP": math.nan,
        "Rp_art_MAPflow": math.nan,
        "Zc_art_dPdQ": math.nan,
        "WK2E_resid_rmse": math.nan,
        "WK2E_resid_nrmse": math.nan,
        "SV_est": math.nan,
        "MAP": math.nan,
        "PP": math.nan,
        "mean_Q": math.nan,
    }


def fit_2e_full_waveform(t: np.ndarray, p: np.ndarray, q: np.ndarray) -> dict[str, float]:
    mask = finite_mask(t, p, q)
    t = t[mask]
    p = p[mask]
    q = q[mask]
    if len(t) < 5 or t[-1] <= t[0]:
        return {"C_art_SVPP": math.nan, "Rp_art_MAPflow": math.nan, "WK2E_resid_rmse": math.nan, "WK2E_resid_nrmse": math.nan}

    dpdt = np.gradient(p, t)
    design = np.column_stack([p, dpdt])
    try:
        coef, *_ = np.linalg.lstsq(design, q, rcond=None)
    except np.linalg.LinAlgError:
        return {"C_art_SVPP": math.nan, "Rp_art_MAPflow": math.nan, "WK2E_resid_rmse": math.nan, "WK2E_resid_nrmse": math.nan}

    inv_rp = float(coef[0])
    c_art = float(coef[1])
    rp = 1.0 / inv_rp if inv_rp > 1e-12 else math.nan
    if not np.isfinite(c_art) or c_art <= 0:
        c_art = math.nan
    rmse, nrmse = residual_2e_with_time(t, p, q, c_art, rp)
    return {
        "C_art_SVPP": c_art,
        "Rp_art_MAPflow": rp,
        "WK2E_resid_rmse": rmse,
        "WK2E_resid_nrmse": nrmse,
    }


def abs_error(estimate: float, reference: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(reference):
        return math.nan
    return abs(estimate - reference)


def rel_error_pct(estimate: float, reference: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(reference) or abs(reference) <= 1e-12:
        return math.nan
    return abs(estimate - reference) / abs(reference) * 100.0


def add_feature_columns(row: dict[str, object], prefix: str, estimates: dict[str, float], reference: dict[str, float]) -> None:
    for feature in FEATURES:
        value = estimates.get(feature, math.nan)
        truth = reference.get(feature, math.nan)
        row[f"{prefix}_{feature}"] = value
        row[f"{prefix}_{feature}_abs_err"] = abs_error(value, truth)
        row[f"{prefix}_{feature}_rel_err_pct"] = rel_error_pct(value, truth)
    row[f"{prefix}_WK2E_resid_nrmse"] = estimates.get("WK2E_resid_nrmse", math.nan)


def run_feature_benchmark(
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    output_dir: Path | None = None,
    metadata_csv: Path | None = None,
    max_scenarios: int | None = None,
) -> pd.DataFrame:
    benchmark_root = benchmark_root.resolve()
    metadata_csv = metadata_csv.resolve() if metadata_csv else benchmark_root / "metadata.csv"
    if output_dir is None:
        output_dir = benchmark_root / "windkessel_feature_estimation"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not metadata_csv.exists():
        raise FileNotFoundError(f"Benchmark metadata not found: {metadata_csv}")
    metadata = pd.read_csv(metadata_csv)
    if max_scenarios is not None:
        metadata = metadata.head(max_scenarios)

    rows: list[dict[str, object]] = []
    for _, meta in metadata.iterrows():
        observed = pd.read_parquet(resolve_path(benchmark_root, meta["observed_path"]))
        truth = pd.read_parquet(resolve_path(benchmark_root, meta["truth_path"]))
        joined = truth.merge(observed, on="time", how="inner")
        t = joined["time"].to_numpy(dtype=float)
        p = joined["P_sas_true"].to_numpy(dtype=float)
        q_true = joined["Q_ao_true"].to_numpy(dtype=float)
        q_obs = joined["I_flow_proxy"].to_numpy(dtype=float)
        v = joined["V_lv_true"].to_numpy(dtype=float) if "V_lv_true" in joined.columns else None
        n_beats = float(meta.get("n_beats", math.nan))

        reference = feature_estimates(t, p, q_true, v=v, n_beats=n_beats)
        point = feature_estimates(t, p, q_obs, v=None, n_beats=n_beats)
        fit2e = fit_2e_full_waveform(t, p, q_obs)

        row = {
            "scenario_id": meta.get("scenario_id"),
            "case_id": meta.get("case_id"),
            "split": meta.get("split"),
            "snr_db": meta.get("snr_db"),
            "actual_snr_db": meta.get("actual_snr_db"),
            "bp_label_fraction": meta.get("bp_label_fraction"),
            "n_beats": meta.get("n_beats"),
            "n_anchor_beats": meta.get("n_anchor_beats"),
            "pressure_source": "dense_truth_pressure_lower_bound",
        }
        add_feature_columns(row, "reference", reference, reference)
        add_feature_columns(row, "point", point, reference)
        add_feature_columns(row, "fit2e", fit2e, reference)
        rows.append(row)

    results = pd.DataFrame(rows)
    results_path = output_dir / "windkessel_feature_estimation_results.csv"
    summary_path = output_dir / "windkessel_feature_estimation_summary.csv"
    report_path = output_dir / "windkessel_feature_estimation_report.md"
    results.to_csv(results_path, index=False)
    summary = summarize_results(results)
    summary.to_csv(summary_path, index=False)
    write_report(report_path, results, summary, benchmark_root, output_dir)
    plot_results(results, output_dir)
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    metrics = [
        "point_C_art_SVPP_rel_err_pct",
        "fit2e_C_art_SVPP_rel_err_pct",
        "point_Rp_art_MAPflow_rel_err_pct",
        "fit2e_Rp_art_MAPflow_rel_err_pct",
        "point_Zc_art_dPdQ_rel_err_pct",
        "point_WK2E_resid_nrmse",
        "fit2e_WK2E_resid_nrmse",
    ]
    present = [metric for metric in metrics if metric in results.columns]
    grouped = results.groupby(["snr_db", "bp_label_fraction"], dropna=False)
    rows = []
    for keys, group in grouped:
        snr_db, bp_fraction = keys
        row = {
            "snr_db": snr_db,
            "bp_label_fraction": bp_fraction,
            "n": len(group),
        }
        for metric in present:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(out_path: Path, results: pd.DataFrame, summary: pd.DataFrame, benchmark_root: Path, output_dir: Path) -> None:
    lines = [
        "# Windkessel Feature Estimation Benchmark",
        "",
        "## Summary",
        "",
        f"- Benchmark root: `{benchmark_root}`",
        f"- Output directory: `{output_dir}`",
        f"- Scenarios: {len(results):,}",
        "",
        "## Interpretation Guardrail",
        "",
        "This is a no-NN lower-bound experiment using dense truth pressure. It tests feature-estimator stability under noisy flow; it does not claim simulator-parameter recovery or a deployed BP predictor.",
        "",
        "## Grouped Error Summary",
        "",
        dataframe_to_markdown(summary) if not summary.empty else "_No rows._",
    ]
    out_path.write_text("\n".join(lines) + "\n")


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_results(results: pd.DataFrame, output_dir: Path) -> None:
    if plt is None or results.empty:
        return
    metrics = [
        ("Rp_art_MAPflow", "Resistance Rp relative error (%)"),
        ("C_art_SVPP", "Compliance proxy C relative error (%)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (feature, title) in zip(axes, metrics):
        for prefix, color in [("point", "#6b7280"), ("fit2e", "#2563eb")]:
            col = f"{prefix}_{feature}_rel_err_pct"
            if col not in results.columns:
                continue
            grouped = results.groupby("snr_db")[col].median().sort_index()
            ax.plot(grouped.index, grouped.values, marker="o", label=prefix, color=color)
        ax.set_xlabel("flow SNR (dB)")
        ax.set_ylabel("median relative error (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "windkessel_feature_errors_vs_snr.png", dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-scenarios", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_feature_benchmark(
        benchmark_root=args.benchmark_root,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        max_scenarios=args.max_scenarios,
    )
    output_dir = args.output_dir or (args.benchmark_root / "windkessel_feature_estimation")
    print("Windkessel feature estimation complete")
    print(f"  scenarios: {len(results):,}")
    print(f"  output:    {output_dir.resolve()}")


if __name__ == "__main__":
    main()
