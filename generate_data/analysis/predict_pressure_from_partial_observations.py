#!/usr/bin/env python3
"""Pressure reconstruction from noisy flow and sparse BP anchors.

This is a lightweight Stage 4 prototype. It intentionally avoids changing the
MATLAB DAE and treats the Windkessel residual as a soft reduced-order
regularizer on a flexible pressure trajectory.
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

try:
    from scipy import sparse
    from scipy.sparse.linalg import lsqr, spsolve
except ModuleNotFoundError:  # pragma: no cover - scipy is available in the project env
    sparse = None
    lsqr = None
    spsolve = None


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_DATA_DIR = SCRIPT_DIR.parent
DEFAULT_BENCHMARK_ROOT = GENERATE_DATA_DIR / "partial_observation_benchmark"


def resolve_path(root: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def integrate(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def downsample_frame(df: pd.DataFrame, n_points: int) -> pd.DataFrame:
    if n_points <= 0 or len(df) <= n_points:
        return df.reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(df) - 1, n_points).round().astype(int))
    return df.iloc[idx].reset_index(drop=True)


def load_scenario(benchmark_root: Path, row: pd.Series, n_points: int) -> pd.DataFrame:
    observed = pd.read_parquet(resolve_path(benchmark_root, row["observed_path"]))
    truth = pd.read_parquet(resolve_path(benchmark_root, row["truth_path"]))
    joined = truth.merge(observed, on="time", how="inner").sort_values("time")
    return downsample_frame(joined, n_points)


def finite_pressure_anchors(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    anchors = frame["P_sas_anchor"].to_numpy(dtype=float)
    mask = frame["bp_anchor_mask"].to_numpy(dtype=bool) & np.isfinite(anchors)
    return anchors, mask


def anchor_interpolation(t: np.ndarray, anchors: np.ndarray, anchor_mask: np.ndarray) -> np.ndarray:
    if anchor_mask.any():
        x = t[anchor_mask]
        y = anchors[anchor_mask]
        return np.interp(t, x, y)
    return np.full_like(t, 80.0, dtype=float)


def derivative_matrix(n: int, dt: float, order: int):
    if sparse is None:
        raise RuntimeError("scipy is required for sparse pressure reconstruction.")
    if order == 1:
        main = np.zeros(n)
        lower = -0.5 * np.ones(n - 1) / dt
        upper = 0.5 * np.ones(n - 1) / dt
        mat = sparse.diags([lower, main, upper], [-1, 0, 1], shape=(n, n), format="lil")
        mat[0, 0] = -1.0 / dt
        mat[0, 1] = 1.0 / dt
        mat[-1, -2] = -1.0 / dt
        mat[-1, -1] = 1.0 / dt
        return mat.tocsr()
    if order == 2:
        main = -2.0 * np.ones(n)
        lower = np.ones(n - 1)
        upper = np.ones(n - 1)
        mat = sparse.diags([lower, main, upper], [-1, 0, 1], shape=(n, n), format="lil")
        mat[0, :] = 0.0
        mat[-1, :] = 0.0
        return mat.tocsr()
    raise ValueError("order must be 1 or 2")


def estimate_windkessel_from_observation(
    t: np.ndarray,
    q: np.ndarray,
    anchors: np.ndarray,
    anchor_mask: np.ndarray,
    beat_index: np.ndarray,
) -> tuple[float, float]:
    finite_q = np.isfinite(q)
    mean_q = integrate(q[finite_q], t[finite_q]) / max(float(t[finite_q][-1] - t[finite_q][0]), 1e-9)
    if anchor_mask.any():
        anchor_values = anchors[anchor_mask]
        mean_p = float(np.nanmean(anchor_values))
        pp = float(np.nanmax(anchor_values) - np.nanmin(anchor_values))
    else:
        mean_p = 80.0
        pp = 40.0
    rp = mean_p / mean_q if np.isfinite(mean_q) and mean_q > 1e-9 else 1.0

    n_beats = max(int(len(np.unique(beat_index))), 1)
    forward_q = np.maximum(q, 0.0)
    sv_proxy = integrate(forward_q[finite_q], t[finite_q]) / n_beats
    c_art = sv_proxy / pp if pp > 1e-9 else 2.0

    if not np.isfinite(rp) or rp <= 0:
        rp = 1.0
    if not np.isfinite(c_art) or c_art <= 0:
        c_art = 2.0
    return float(np.clip(c_art, 0.1, 8.0)), float(np.clip(rp, 0.1, 5.0))


def solve_pressure_smoother(
    t: np.ndarray,
    q: np.ndarray,
    anchors: np.ndarray,
    anchor_mask: np.ndarray,
    c_art: float,
    rp: float,
    lambda_wk: float = 0.0,
    lambda_smooth: float = 1e-4,
    baseline: np.ndarray | None = None,
    lambda_baseline: float = 0.0,
) -> np.ndarray:
    if sparse is None or lsqr is None:
        raise RuntimeError("scipy is required for sparse pressure reconstruction.")
    n = len(t)
    dt = float(np.median(np.diff(t)))
    rows = []
    rhs = []

    if anchor_mask.any():
        selector = sparse.eye(n, format="csr")[np.nonzero(anchor_mask)[0], :]
        rows.append(selector)
        rhs.append(anchors[anchor_mask])

    if lambda_wk > 0:
        d1 = derivative_matrix(n, dt, order=1)
        wk_operator = (1.0 / rp) * sparse.eye(n, format="csr") + c_art * d1
        rows.append(math.sqrt(lambda_wk) * wk_operator)
        rhs.append(math.sqrt(lambda_wk) * q)

    if lambda_smooth > 0:
        d2 = derivative_matrix(n, dt, order=2)
        rows.append(math.sqrt(lambda_smooth) * d2)
        rhs.append(np.zeros(n))

    if baseline is not None and lambda_baseline > 0:
        rows.append(math.sqrt(lambda_baseline) * sparse.eye(n, format="csr"))
        rhs.append(math.sqrt(lambda_baseline) * baseline)

    if not rows:
        return np.full(n, 80.0)

    matrix = sparse.vstack(rows, format="csr")
    target = np.concatenate(rhs)
    if spsolve is not None:
        lhs = matrix.T @ matrix + 1e-8 * sparse.eye(n, format="csr")
        rhs_vec = matrix.T @ target
        solution = spsolve(lhs.tocsc(), rhs_vec)
        if np.all(np.isfinite(solution)):
            return np.asarray(solution, dtype=float)
    result = lsqr(matrix, target, atol=1e-6, btol=1e-6, iter_lim=500)
    return result[0]


def residual_nrmse(t: np.ndarray, p: np.ndarray, q: np.ndarray, c_art: float, rp: float) -> float:
    if not np.isfinite(c_art) or not np.isfinite(rp) or rp <= 0:
        return math.nan
    dpdt = np.gradient(p, t)
    residual = p / rp + c_art * dpdt - q
    rmse = float(np.sqrt(np.mean(residual**2)))
    scale = float(np.sqrt(np.mean(q**2)))
    return rmse / scale if scale > 1e-9 else math.nan


def pressure_metrics(t: np.ndarray, pred: np.ndarray, truth: np.ndarray, anchor_mask: np.ndarray) -> dict[str, float]:
    duration = max(float(t[-1] - t[0]), 1e-9)
    unanchored = ~anchor_mask
    if np.any(unanchored):
        unanchored_rmse = float(np.sqrt(np.mean((pred[unanchored] - truth[unanchored]) ** 2)))
        unanchored_mae = float(np.mean(np.abs(pred[unanchored] - truth[unanchored])))
    else:
        unanchored_rmse = math.nan
        unanchored_mae = math.nan
    if np.any(anchor_mask):
        anchor_rmse = float(np.sqrt(np.mean((pred[anchor_mask] - truth[anchor_mask]) ** 2)))
        anchor_mae = float(np.mean(np.abs(pred[anchor_mask] - truth[anchor_mask])))
    else:
        anchor_rmse = math.nan
        anchor_mae = math.nan
    return {
        "waveform_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "waveform_mae": float(np.mean(np.abs(pred - truth))),
        "unanchored_rmse": unanchored_rmse,
        "unanchored_mae": unanchored_mae,
        "anchor_rmse": anchor_rmse,
        "anchor_mae": anchor_mae,
        "sbp_abs_err": abs(float(np.max(pred)) - float(np.max(truth))),
        "dbp_abs_err": abs(float(np.min(pred)) - float(np.min(truth))),
        "map_abs_err": abs(integrate(pred, t) / duration - integrate(truth, t) / duration),
        "pp_abs_err": abs((float(np.max(pred)) - float(np.min(pred))) - (float(np.max(truth)) - float(np.min(truth)))),
    }


def reconstruct_methods(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, float, float]]:
    t = frame["time"].to_numpy(dtype=float)
    q = frame["I_flow_proxy"].to_numpy(dtype=float)
    anchors, anchor_mask = finite_pressure_anchors(frame)
    beat_index = frame["beat_index"].to_numpy(dtype=int)
    c_art, rp = estimate_windkessel_from_observation(t, q, anchors, anchor_mask, beat_index)
    anchor_baseline = anchor_interpolation(t, anchors, anchor_mask)
    return {
        "anchor_interp": (anchor_baseline, c_art, rp),
        "smooth_anchor": (
            solve_pressure_smoother(
                t,
                q,
                anchors,
                anchor_mask,
                c_art,
                rp,
                lambda_wk=0.0,
                lambda_smooth=0.5,
                baseline=anchor_baseline,
                lambda_baseline=0.05,
            ),
            c_art,
            rp,
        ),
        "wkpinn_smoother": (
            solve_pressure_smoother(
                t,
                q,
                anchors,
                anchor_mask,
                c_art,
                rp,
                lambda_wk=1.0,
                lambda_smooth=0.05,
                baseline=anchor_baseline,
                lambda_baseline=0.01,
            ),
            c_art,
            rp,
        ),
    }


def run_pressure_prediction_benchmark(
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    output_dir: Path | None = None,
    metadata_csv: Path | None = None,
    n_points: int = 400,
    max_scenarios: int | None = None,
) -> pd.DataFrame:
    benchmark_root = benchmark_root.resolve()
    metadata_csv = metadata_csv.resolve() if metadata_csv else benchmark_root / "metadata.csv"
    if output_dir is None:
        output_dir = benchmark_root / "pressure_prediction"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_csv)
    if max_scenarios is not None:
        metadata = metadata.head(max_scenarios)

    rows: list[dict[str, object]] = []
    example_predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for _, meta in metadata.iterrows():
        frame = load_scenario(benchmark_root, meta, n_points=n_points)
        t = frame["time"].to_numpy(dtype=float)
        truth = frame["P_sas_true"].to_numpy(dtype=float)
        q = frame["I_flow_proxy"].to_numpy(dtype=float)
        _, anchor_mask = finite_pressure_anchors(frame)
        methods = reconstruct_methods(frame)
        for method, (pred, c_art, rp) in methods.items():
            metric_row: dict[str, object] = {
                "scenario_id": meta["scenario_id"],
                "case_id": meta["case_id"],
                "split": meta["split"],
                "snr_db": meta["snr_db"],
                "bp_label_fraction": meta["bp_label_fraction"],
                "method": method,
                "n_points": n_points,
                "estimated_C_art": c_art,
                "estimated_Rp_art": rp,
                "wk_resid_nrmse": residual_nrmse(t, pred, q, c_art, rp),
                "truth_used_for": "evaluation_only",
            }
            metric_row.update(pressure_metrics(t, pred, truth, anchor_mask))
            rows.append(metric_row)
            if method in {"anchor_interp", "wkpinn_smoother"} and method not in example_predictions:
                example_predictions[method] = (t, pred, truth)

    results = pd.DataFrame(rows)
    summary = summarize_results(results)
    results.to_csv(output_dir / "pressure_prediction_results.csv", index=False)
    summary.to_csv(output_dir / "pressure_prediction_summary.csv", index=False)
    write_report(output_dir / "pressure_prediction_report.md", results, summary, benchmark_root, output_dir)
    plot_summary(summary, output_dir / "pressure_prediction_rmse_by_method.png")
    plot_example(example_predictions, output_dir / "pressure_prediction_example_waveforms.png")
    return results


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    rows = []
    grouped = results.groupby(["method", "snr_db", "bp_label_fraction"], dropna=False)
    metrics = [
        "waveform_rmse",
        "unanchored_rmse",
        "anchor_rmse",
        "sbp_abs_err",
        "dbp_abs_err",
        "map_abs_err",
        "pp_abs_err",
        "wk_resid_nrmse",
    ]
    for keys, group in grouped:
        method, snr_db, bp_fraction = keys
        row = {"method": method, "snr_db": snr_db, "bp_label_fraction": bp_fraction, "n": len(group)}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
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
        "# Pressure Prediction Prototype",
        "",
        "## Summary",
        "",
        f"- Benchmark root: `{benchmark_root}`",
        f"- Output directory: `{output_dir}`",
        f"- Scenario-method rows: {len(results):,}",
        "",
        "## Interpretation Guardrail",
        "",
        "This is a lightweight WPINN-style pressure reconstruction prototype. `wkpinn_smoother` uses a soft 2E Windkessel residual on the predicted pressure trajectory; it is not a trained neural WPINN and does not change the DAE.",
        "",
        "## Grouped Metrics",
        "",
        dataframe_to_markdown(summary),
    ]
    out_path.write_text("\n".join(lines) + "\n")


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    if plt is None or summary.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, group in summary.groupby("method"):
        collapsed = group.groupby("snr_db")["waveform_rmse_median"].mean().sort_index()
        ax.plot(collapsed.index, collapsed.values, marker="o", label=method)
    ax.set_xlabel("flow SNR (dB)")
    ax.set_ylabel("median waveform RMSE (mmHg)")
    ax.set_title("Pressure Reconstruction Error")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_example(examples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> None:
    if plt is None or not examples:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    truth_plotted = False
    for method, (t, pred, truth) in examples.items():
        if not truth_plotted:
            ax.plot(t, truth, color="#111827", linewidth=1.5, label="truth P_sas")
            truth_plotted = True
        ax.plot(t, pred, linewidth=1.1, label=method)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pressure (mmHg)")
    ax.set_title("Example Pressure Reconstruction")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-points", type=int, default=400)
    parser.add_argument("--max-scenarios", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_pressure_prediction_benchmark(
        benchmark_root=args.benchmark_root,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        n_points=args.n_points,
        max_scenarios=args.max_scenarios,
    )
    output_dir = args.output_dir or (args.benchmark_root / "pressure_prediction")
    print("Pressure prediction complete")
    print(f"  rows:   {len(results):,}")
    print(f"  output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
