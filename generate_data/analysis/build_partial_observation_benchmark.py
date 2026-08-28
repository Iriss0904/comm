#!/usr/bin/env python3
"""Build a partial-observation benchmark from exported V4 simulator cases.

The benchmark mirrors the WPINN paper's useful regime: dense pressure and
simulator parameters are hidden, while the learner receives a noisy flow proxy
and sparse BP anchor beats.
"""

from __future__ import annotations

import argparse
import math
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_DATA_DIR = SCRIPT_DIR.parent
DEFAULT_DATASET_ROOT = GENERATE_DATA_DIR / "clinical_batch_results_v4"
DEFAULT_OUTPUT_ROOT = GENERATE_DATA_DIR / "partial_observation_benchmark"
DEFAULT_SNRS = (3.0, 6.0, 15.0, 30.0)
DEFAULT_BP_FRACTIONS = (0.05, 0.10, 0.20)


def case_id_to_label(case_id: object) -> str:
    if isinstance(case_id, str) and case_id.startswith("case_"):
        return case_id
    try:
        return f"case_{int(float(case_id)):04d}"
    except Exception:  # noqa: BLE001
        text = str(case_id)
        return text if text.startswith("case_") else f"case_{text}"


def stable_seed(base_seed: int, *parts: object) -> int:
    text = "|".join([str(base_seed), *[str(part) for part in parts]])
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def snr_token(snr_db: float) -> str:
    return f"snr{int(round(snr_db)):02d}db"


def fraction_token(fraction: float) -> str:
    return f"bp{int(round(fraction * 1000)):03d}"


def split_cases(
    case_ids: list[str],
    seed: int,
    fracs: tuple[float, float, float],
) -> dict[str, str]:
    if len(fracs) != 3 or any(frac < 0 for frac in fracs) or sum(fracs) <= 0:
        raise ValueError("split fractions must be three non-negative values with positive sum.")
    norm = np.asarray(fracs, dtype=float) / float(sum(fracs))
    shuffled = sorted(case_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = min(int(round(n * norm[0])), n)
    n_val = min(int(round(n * norm[1])), max(n - n_train, 0))
    split_map: dict[str, str] = {}
    for pos, case_id in enumerate(shuffled):
        if pos < n_train:
            split_map[case_id] = "train"
        elif pos < n_train + n_val:
            split_map[case_id] = "validation"
        else:
            split_map[case_id] = "test"
    return split_map


def add_flow_noise(q: np.ndarray, snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    signal_power = float(np.mean(np.asarray(q, dtype=float) ** 2))
    if not np.isfinite(signal_power) or signal_power <= 0:
        return q.copy(), 0.0, math.nan
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise_std = math.sqrt(noise_power)
    noise = rng.normal(0.0, noise_std, size=q.shape)
    noisy = q + noise
    measured_noise_power = float(np.mean(noise**2))
    actual_snr = 10.0 * math.log10(signal_power / measured_noise_power) if measured_noise_power > 0 else math.inf
    return noisy, noise_std, actual_snr


def beat_indices(time: np.ndarray, rr: float) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(rr) or rr <= 0:
        raise ValueError("RR interval must be positive and finite.")
    beat_idx = np.floor((time - float(time[0])) / rr).astype(int)
    values, counts = np.unique(beat_idx, return_counts=True)
    valid = values[counts >= 3]
    return beat_idx, valid


def select_anchor_beats(
    valid_beats: np.ndarray,
    label_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(valid_beats) == 0 or label_fraction <= 0:
        return np.asarray([], dtype=int)
    n_select = min(max(int(math.ceil(len(valid_beats) * label_fraction)), 1), len(valid_beats))
    selected = rng.choice(valid_beats, size=n_select, replace=False)
    return np.sort(selected.astype(int))


def resolve_cases(cases_csv: Path | None, dataset_root: Path, max_cases: int | None) -> pd.DataFrame:
    if cases_csv is None:
        cases_csv = dataset_root / "cases.csv"
    if cases_csv.exists():
        cases = pd.read_csv(cases_csv)
        if "case_id" not in cases.columns:
            raise ValueError(f"{cases_csv} must contain a case_id column.")
        cases = cases.copy()
        cases["case_id"] = cases["case_id"].map(case_id_to_label)
    else:
        timeseries_dir = dataset_root / "timeseries"
        paths = sorted(timeseries_dir.glob("case_*_timeseries.parquet"))
        if not paths:
            raise FileNotFoundError(
                f"No cases.csv found at {cases_csv}, and no time-series parquet files found under {timeseries_dir}."
            )
        cases = pd.DataFrame({"case_id": [path.name.replace("_timeseries.parquet", "") for path in paths]})

    if max_cases is not None:
        cases = cases.head(max_cases)
    return cases.reset_index(drop=True)


def truth_frame(ts: pd.DataFrame) -> pd.DataFrame:
    cols = ["time", "P_sas", "Q_ao"]
    optional = [col for col in ["V_lv"] if col in ts.columns]
    out = ts[cols + optional].copy()
    rename = {"P_sas": "P_sas_true", "Q_ao": "Q_ao_true", "V_lv": "V_lv_true"}
    return out.rename(columns=rename)


def relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def build_benchmark(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    cases_csv: Path | None = None,
    snr_db_values: tuple[float, ...] = DEFAULT_SNRS,
    bp_label_fractions: tuple[float, ...] = DEFAULT_BP_FRACTIONS,
    seed: int = 42,
    split_fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
    max_cases: int | None = None,
) -> pd.DataFrame:
    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()
    observed_dir = output_root / "observed"
    truth_dir = output_root / "truth"
    split_dir = output_root / "splits"
    for path in (observed_dir, truth_dir, split_dir):
        path.mkdir(parents=True, exist_ok=True)

    cases = resolve_cases(cases_csv, dataset_root, max_cases)
    split_map = split_cases(cases["case_id"].astype(str).tolist(), seed, split_fracs)
    timeseries_dir = dataset_root / "timeseries"
    metadata_rows: list[dict[str, object]] = []

    for _, case_row in cases.iterrows():
        case_id = case_id_to_label(case_row["case_id"])
        ts_path = timeseries_dir / f"{case_id}_timeseries.parquet"
        if not ts_path.exists():
            raise FileNotFoundError(f"Missing time-series parquet for {case_id}: {ts_path}")

        ts = pd.read_parquet(ts_path)
        required = {"time", "P_sas", "Q_ao"}
        missing = required.difference(ts.columns)
        if missing:
            raise ValueError(f"{ts_path} missing required columns: {sorted(missing)}")

        ts = ts.sort_values("time").reset_index(drop=True)
        t = ts["time"].to_numpy(dtype=float)
        p = ts["P_sas"].to_numpy(dtype=float)
        q = ts["Q_ao"].to_numpy(dtype=float)
        mask = np.isfinite(t) & np.isfinite(p) & np.isfinite(q)
        if mask.sum() < 5:
            raise ValueError(f"{case_id} has fewer than 5 finite samples.")
        ts = ts.loc[mask].reset_index(drop=True)
        t = ts["time"].to_numpy(dtype=float)
        p = ts["P_sas"].to_numpy(dtype=float)
        q = ts["Q_ao"].to_numpy(dtype=float)

        hr = float(case_row.get("param_HR", case_row.get("HR", np.nan)))
        if not np.isfinite(hr) or hr <= 0:
            raise ValueError(f"{case_id} is missing a finite HR/param_HR value needed for beat anchors.")
        rr = 60.0 / hr
        beat_idx, valid_beats = beat_indices(t, rr)

        truth_path = truth_dir / f"{case_id}_truth.parquet"
        truth_frame(ts).to_parquet(truth_path, index=False)

        for snr_db in snr_db_values:
            for bp_fraction in bp_label_fractions:
                scenario_id = f"{case_id}_{snr_token(snr_db)}_{fraction_token(bp_fraction)}"
                rng = np.random.default_rng(stable_seed(seed, scenario_id))
                noisy_q, noise_std, actual_snr = add_flow_noise(q, snr_db, rng)
                anchors = select_anchor_beats(valid_beats, bp_fraction, rng)
                anchor_mask = np.isin(beat_idx, anchors)

                observed = pd.DataFrame(
                    {
                        "time": t,
                        "I_flow_proxy": noisy_q,
                        "P_sas_anchor": np.where(anchor_mask, p, np.nan),
                        "bp_anchor_mask": anchor_mask,
                        "beat_index": beat_idx,
                    }
                )
                observed_path = observed_dir / f"{scenario_id}_observed.parquet"
                observed.to_parquet(observed_path, index=False)

                row = {
                    "scenario_id": scenario_id,
                    "case_id": case_id,
                    "split": split_map[case_id],
                    "snr_db": float(snr_db),
                    "actual_snr_db": actual_snr,
                    "flow_noise_std": noise_std,
                    "bp_label_fraction": float(bp_fraction),
                    "n_samples": int(len(observed)),
                    "n_beats": int(len(valid_beats)),
                    "n_anchor_beats": int(len(anchors)),
                    "n_anchor_samples": int(anchor_mask.sum()),
                    "rr_seconds": rr,
                    "observed_path": relative(observed_path, output_root),
                    "truth_path": relative(truth_path, output_root),
                    "source_timeseries_path": str(ts_path),
                }
                for col, value in case_row.items():
                    if col == "case_id":
                        continue
                    if col.startswith("param_") or col in {"SBP", "DBP", "MAP", "PP", "CO", "SV_lv", "EF_lv"}:
                        row[col] = value
                metadata_rows.append(row)

    metadata = pd.DataFrame(metadata_rows)
    metadata_path = output_root / "metadata.csv"
    metadata.to_csv(metadata_path, index=False)
    write_split_files(metadata, split_dir)
    write_report(output_root / "partial_observation_benchmark_report.md", metadata, dataset_root, output_root)
    return metadata


def write_split_files(metadata: pd.DataFrame, split_dir: Path) -> None:
    for split, group in metadata.groupby("split"):
        group[["scenario_id", "case_id"]].to_csv(split_dir / f"{split}.csv", index=False)


def write_report(out_path: Path, metadata: pd.DataFrame, dataset_root: Path, output_root: Path) -> None:
    lines = [
        "# Partial-Observation Benchmark",
        "",
        "## Summary",
        "",
        f"- Source dataset root: `{dataset_root}`",
        f"- Output root: `{output_root}`",
        f"- Scenarios: {len(metadata):,}",
        f"- Cases: {metadata['case_id'].nunique():,}",
        f"- SNR levels: {', '.join(str(x) for x in sorted(metadata['snr_db'].unique()))}",
        f"- BP label fractions: {', '.join(str(x) for x in sorted(metadata['bp_label_fraction'].unique()))}",
        "",
        "## Observation Contract",
        "",
        "- Observed: `time`, noisy `I_flow_proxy`, sparse `P_sas_anchor`, `bp_anchor_mask`, and `beat_index`.",
        "- Hidden truth: dense `P_sas_true`, dense `Q_ao_true`, optional `V_lv_true`, and `param_*` values in `metadata.csv`.",
        "- Windkessel residuals should be interpreted as reduced-order consistency signals, not health cutoffs.",
    ]
    out_path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cases-csv", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--snr-db", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--bp-label-fractions", type=float, nargs="+", default=list(DEFAULT_BP_FRACTIONS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-fracs", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_benchmark(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        cases_csv=args.cases_csv,
        snr_db_values=tuple(args.snr_db),
        bp_label_fractions=tuple(args.bp_label_fractions),
        seed=args.seed,
        split_fracs=tuple(args.split_fracs),
        max_cases=args.max_cases,
    )
    print("Partial-observation benchmark complete")
    print(f"  scenarios: {len(metadata):,}")
    print(f"  output:    {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
