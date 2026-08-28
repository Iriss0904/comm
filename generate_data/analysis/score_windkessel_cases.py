#!/usr/bin/env python3
"""Windkessel-based multivariate scoring for virtual patient batches.

The scorer keeps plausible disease phenotypes and rejects only cases that are
physically invalid, outside broad human-plausible ranges, or extreme
Windkessel-residual outliers.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


SCRIPT_DIR = Path(__file__).resolve().parent
GENERATE_DATA_DIR = SCRIPT_DIR.parent
DEFAULT_DATASET_ROOT = GENERATE_DATA_DIR / "clinical_batch_results_v4"


@dataclass(frozen=True)
class RangeSpec:
    name: str
    normal: tuple[float, float]
    soft: tuple[float, float]
    hard: tuple[float, float]
    units: str
    rationale: str


RANGE_SPECS = {
    "C_art_SVPP": RangeSpec(
        name="C_art_SVPP",
        normal=(1.0, 2.7),
        soft=(0.3, 4.0),
        hard=(0.2, 4.5),
        units="mL/mmHg",
        rationale="SV/PP compliance proxy; normal anchored near adult control values and broad in-silico ranges.",
    ),
    "Rp_art_MAPflow": RangeSpec(
        name="Rp_art_MAPflow",
        normal=(0.6, 1.2),
        soft=(0.2, 3.0),
        hard=(0.15, 3.5),
        units="mmHg*s/mL",
        rationale="MAP/flow resistance proxy; consistent with clinical SVR converted to mmHg*s/mL.",
    ),
    "Zc_art_dPdQ": RangeSpec(
        name="Zc_art_dPdQ",
        normal=(0.035, 0.08),
        soft=(0.005, 0.25),
        hard=(0.001, 0.35),
        units="mmHg*s/mL",
        rationale="Aortic characteristic impedance proxy; normal anchored near in-silico aortic impedance values.",
    ),
    "wk_tau": RangeSpec(
        name="wk_tau",
        normal=(0.5, 2.0),
        soft=(0.2, 3.0),
        hard=(0.1, 4.0),
        units="s",
        rationale="Windkessel time constant Rp*C; broad human-plausible arterial decay scale.",
    ),
}


CLINICAL_SPECS = {
    "MAP": RangeSpec("MAP", (70, 105), (50, 150), (30, 190), "mmHg", "Mean arterial pressure."),
    "CO": RangeSpec("CO", (4.0, 8.0), (2.5, 12.0), (0.5, 20.0), "L/min", "Cardiac output."),
    "SV_lv": RangeSpec("SV_lv", (50, 120), (10, 200), (5, 250), "mL", "Left-ventricular stroke volume."),
    "EF_lv": RangeSpec("EF_lv", (52, 75), (35, 85), (0, 95), "%", "Left-ventricular ejection fraction."),
}


WAVEFORM_DIAGNOSTIC_COLUMNS = [
    "Zc_art_dPdQ",
    "WK2E_resid_nrmse",
]


PHENOTYPE_ORDER = [
    "healthy_like",
    "high_resistance_hypertension",
    "stiff_artery_high_pulse_pressure",
    "low_output_high_afterload",
    "low_resistance_high_output",
    "windkessel_residual_high",
    "nonphysiologic",
]


REPRESENTATIVE_FEATURE_COLUMNS = [
    "MAP",
    "PP",
    "CO",
    "C_art_SVPP",
    "Rp_art_MAPflow",
    "Zc_art_dPdQ",
    "wk_tau",
    "WK2E_resid_nrmse",
]


def finite_series(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values[np.isfinite(values)]


def score_against_range(value: float, spec: RangeSpec) -> tuple[int, bool, str]:
    if not np.isfinite(value):
        return 3, True, f"{spec.name}=missing"
    if value < spec.hard[0] or value > spec.hard[1]:
        return 3, True, f"{spec.name}={value:.4g} outside hard [{spec.hard[0]}, {spec.hard[1]}]"
    if spec.normal[0] <= value <= spec.normal[1]:
        return 0, False, ""
    if spec.soft[0] <= value <= spec.soft[1]:
        return 1, False, f"{spec.name} borderline"
    return 2, False, f"{spec.name} abnormal-but-plausible"


def score_bp(row: pd.Series) -> tuple[int, bool, str, str]:
    sbp = float(row.get("SBP", np.nan))
    dbp = float(row.get("DBP", np.nan))

    if not np.isfinite(sbp) or not np.isfinite(dbp):
        return 3, True, "BP missing", "missing"
    if sbp <= dbp:
        return 3, True, f"SBP<=DBP ({sbp:.1f}<={dbp:.1f})", "nonphysical"
    if sbp < 50 or sbp > 260 or dbp < 20 or dbp > 150:
        return 3, True, f"BP outside hard plausible range ({sbp:.1f}/{dbp:.1f})", "extreme"

    if sbp < 90 or dbp < 50:
        return 2, False, "hypotensive-but-plausible", "hypotensive"
    if sbp < 120 and dbp < 80:
        return 0, False, "", "normal"
    if sbp < 130 and dbp < 80:
        return 1, False, "elevated BP", "elevated"
    if sbp < 140 or dbp < 90:
        return 1, False, "stage1 hypertension range", "stage1"
    if sbp >= 180 or dbp >= 120:
        return 2, False, "hypertensive-crisis range but plausible", "crisis"
    return 2, False, "stage2 hypertension range", "stage2"


def add_or_compute_windkessel_diagnostics(df: pd.DataFrame, dataset_root: Path) -> pd.DataFrame:
    df = add_summary_level_windkessel_diagnostics(df)

    missing = [col for col in WAVEFORM_DIAGNOSTIC_COLUMNS if col not in df.columns]
    if not missing:
        return df

    timeseries_dir = dataset_root / "timeseries"
    if not timeseries_dir.exists():
        print(
            "Waveform-only diagnostic columns are unavailable "
            f"({missing}), and no timeseries directory was found at {timeseries_dir}. "
            "Proceeding with summary-level Windkessel scoring only."
        )
        return df

    print(f"Missing diagnostic columns {missing}; recomputing from {timeseries_dir} ...")
    diag_rows: list[dict[str, float]] = []
    for idx, row in df.iterrows():
        case_label = case_id_to_label(row.get("case_id", idx + 1))
        ts_path = timeseries_dir / f"{case_label}_timeseries.parquet"
        if not ts_path.exists():
            diag_rows.append(empty_diag())
            continue
        try:
            ts = pd.read_parquet(ts_path, columns=["time", "P_sas", "Q_ao", "V_lv"])
            diag_rows.append(compute_window_diagnostics(ts))
        except Exception as exc:  # noqa: BLE001
            diag = empty_diag()
            diag["diagnostic_error"] = str(exc)
            diag_rows.append(diag)

        if (idx + 1) % 1000 == 0:
            print(f"  recomputed {idx + 1:,}/{len(df):,} cases")

    diag_df = pd.DataFrame(diag_rows, index=df.index)
    for col in diag_df.columns:
        if col not in df.columns:
            df[col] = diag_df[col]
    return df


def add_summary_level_windkessel_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "mean_Qao" not in df.columns and "CO" in df.columns:
        # CO is L/min. Convert to mL/s to match Q_ao units in the simulator.
        df["mean_Qao"] = pd.to_numeric(df["CO"], errors="coerce") * 1000.0 / 60.0
    if "C_art_SVPP" not in df.columns and {"SV_lv", "PP"}.issubset(df.columns):
        sv = pd.to_numeric(df["SV_lv"], errors="coerce")
        pp = pd.to_numeric(df["PP"], errors="coerce")
        df["C_art_SVPP"] = np.where(pp > 1e-9, sv / pp, np.nan)
    if "Rp_art_MAPflow" not in df.columns and {"MAP", "mean_Qao"}.issubset(df.columns):
        map_val = pd.to_numeric(df["MAP"], errors="coerce")
        mean_q = pd.to_numeric(df["mean_Qao"], errors="coerce")
        df["Rp_art_MAPflow"] = np.where(mean_q > 1e-9, map_val / mean_q, np.nan)
    return df


def case_id_to_label(case_id: object) -> str:
    if isinstance(case_id, str) and case_id.startswith("case_"):
        return case_id
    try:
        return f"case_{int(float(case_id)):04d}"
    except Exception:  # noqa: BLE001
        text = str(case_id)
        return text if text.startswith("case_") else f"case_{text}"


def empty_diag() -> dict[str, float]:
    return {
        "mean_Qao": np.nan,
        "C_art_SVPP": np.nan,
        "Rp_art_MAPflow": np.nan,
        "Zc_art_dPdQ": np.nan,
        "WK2E_resid_rmse": np.nan,
        "WK2E_resid_nrmse": np.nan,
        "WK3E_resid_rmse": np.nan,
        "WK3E_resid_nrmse": np.nan,
    }


def compute_window_diagnostics(ts: pd.DataFrame) -> dict[str, float]:
    t = ts["time"].to_numpy(dtype=float)
    p = ts["P_sas"].to_numpy(dtype=float)
    q = ts["Q_ao"].to_numpy(dtype=float)
    v = ts["V_lv"].to_numpy(dtype=float)
    mask = np.isfinite(t) & np.isfinite(p) & np.isfinite(q) & np.isfinite(v)
    t, p, q, v = t[mask], p[mask], q[mask], v[mask]
    if len(t) < 5 or t[-1] <= t[0]:
        return empty_diag()

    duration = t[-1] - t[0]
    sbp = np.max(p)
    dbp = np.min(p)
    pp = sbp - dbp
    sv = np.max(v) - np.min(v)
    map_val = np.trapz(p, t) / duration
    mean_q = np.trapz(q, t) / duration

    c_art = sv / pp if pp > 1e-9 else np.nan
    rp = map_val / mean_q if mean_q > 1e-9 else np.nan
    dpdt = np.gradient(p, t)
    dqdt = np.gradient(q, t)
    max_dqdt = np.max(np.abs(dqdt))
    zc = np.max(np.abs(dpdt)) / max_dqdt if max_dqdt > 1e-9 else np.nan

    r2, r2n = residual_2e(p, q, dpdt, c_art, rp)
    r3, r3n = residual_3e(p, q, dpdt, dqdt, c_art, rp, zc)
    return {
        "mean_Qao": mean_q,
        "C_art_SVPP": c_art,
        "Rp_art_MAPflow": rp,
        "Zc_art_dPdQ": zc,
        "WK2E_resid_rmse": r2,
        "WK2E_resid_nrmse": r2n,
        "WK3E_resid_rmse": r3,
        "WK3E_resid_nrmse": r3n,
    }


def residual_2e(p: np.ndarray, q: np.ndarray, dpdt: np.ndarray, c_art: float, rp: float) -> tuple[float, float]:
    if not np.isfinite(c_art) or not np.isfinite(rp) or rp <= 0:
        return np.nan, np.nan
    residual = p / rp + c_art * dpdt - q
    rmse = float(np.sqrt(np.mean(residual**2)))
    return rmse, normalize_rmse(rmse, q)


def residual_3e(
    p: np.ndarray,
    q: np.ndarray,
    dpdt: np.ndarray,
    dqdt: np.ndarray,
    c_art: float,
    rp: float,
    zc: float,
) -> tuple[float, float]:
    if not np.isfinite(c_art) or not np.isfinite(rp) or not np.isfinite(zc) or rp <= 0 or zc < 0:
        return np.nan, np.nan
    residual = p / rp + c_art * dpdt - (1 + zc / rp) * q - c_art * zc * dqdt
    rmse = float(np.sqrt(np.mean(residual**2)))
    return rmse, normalize_rmse(rmse, q)


def normalize_rmse(rmse: float, q: np.ndarray) -> float:
    scale = float(np.sqrt(np.mean(q**2)))
    if not np.isfinite(rmse) or not np.isfinite(scale) or scale <= 1e-9:
        return np.nan
    return rmse / scale


def score_cases(
    df: pd.DataFrame,
    residual_col: str = "WK2E_resid_nrmse",
    residual_soft_quantile: float = 0.95,
    residual_hard_quantile: float = 0.995,
    frozen_thresholds: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    df = df.copy()
    df["wk_tau"] = pd.to_numeric(df["C_art_SVPP"], errors="coerce") * pd.to_numeric(
        df["Rp_art_MAPflow"], errors="coerce"
    )

    first_pass_hard = []
    first_pass_scores = []
    bp_labels = []
    soft_notes = []

    for _, row in df.iterrows():
        hard_reasons: list[str] = []
        notes: list[str] = []
        total = 0

        bp_score, bp_hard, bp_reason, bp_label = score_bp(row)
        total += min(bp_score, 2)
        bp_labels.append(bp_label)
        if bp_hard:
            hard_reasons.append(bp_reason)
        elif bp_reason:
            notes.append(bp_reason)

        for col, spec in {**RANGE_SPECS, **CLINICAL_SPECS}.items():
            if col not in df.columns:
                continue
            score, hard, reason = score_against_range(float(row.get(col, np.nan)), spec)
            total += min(score, 2)
            if hard:
                hard_reasons.append(reason)
            elif reason:
                notes.append(reason)

        first_pass_hard.append(hard_reasons)
        first_pass_scores.append(total)
        soft_notes.append(notes)

    residual_available = residual_col in df.columns and finite_series(df[residual_col]).size > 0
    residual_values = (
        pd.to_numeric(df[residual_col], errors="coerce")
        if residual_available
        else pd.Series(np.nan, index=df.index)
    )
    if frozen_thresholds is not None:
        required_thresholds = {
            "residual_q75", "residual_qsoft", "residual_qhard",
            "residual_soft_quantile", "residual_hard_quantile",
            "residual_reference_n", "residual_hard_enabled", "residual_available",
        }
        missing_thresholds = required_thresholds - set(frozen_thresholds)
        if missing_thresholds:
            raise ValueError(f"Frozen thresholds are missing: {sorted(missing_thresholds)}")
        if bool(frozen_thresholds["residual_available"]) and not residual_available:
            # Preserve the fixed policy: unavailable/missing diagnostics reject,
            # rather than silently falling back to a holdout-fitted threshold.
            residual_available = True
        resid_reference_n = int(frozen_thresholds["residual_reference_n"])
        resid_q75 = float(frozen_thresholds["residual_q75"])
        resid_qsoft = float(frozen_thresholds["residual_qsoft"])
        resid_qhard = float(frozen_thresholds["residual_qhard"])
        residual_soft_quantile = float(frozen_thresholds["residual_soft_quantile"])
        residual_hard_quantile = float(frozen_thresholds["residual_hard_quantile"])
        residual_hard_enabled = bool(frozen_thresholds["residual_hard_enabled"])
        residual_available = bool(frozen_thresholds["residual_available"])
    else:
        plausible_mask = np.array([len(reasons) == 0 for reasons in first_pass_hard])
        reference_residuals = residual_values[plausible_mask & np.isfinite(residual_values)]
        if len(reference_residuals) >= 20:
            resid_reference_n = int(len(reference_residuals))
            resid_q75 = float(reference_residuals.quantile(0.75))
            resid_qsoft = float(reference_residuals.quantile(residual_soft_quantile))
            resid_qhard = float(reference_residuals.quantile(residual_hard_quantile))
        else:
            finite_resid = residual_values[np.isfinite(residual_values)]
            resid_reference_n = int(len(finite_resid))
            resid_q75 = float(finite_resid.quantile(0.75)) if len(finite_resid) else np.nan
            resid_qsoft = float(finite_resid.quantile(residual_soft_quantile)) if len(finite_resid) else np.nan
            resid_qhard = float(finite_resid.quantile(residual_hard_quantile)) if len(finite_resid) else np.nan
        residual_hard_enabled = resid_reference_n >= 100

    residual_scores = []
    categories = []
    phenotypes = []
    primary_phenotypes = []
    filter_pass = []
    hard_reason_text = []
    note_text = []
    total_scores = []

    for pos, (_, row) in enumerate(df.iterrows()):
        hard_reasons = list(first_pass_hard[pos])
        notes = list(soft_notes[pos])
        bp_label = bp_labels[pos]
        total = int(first_pass_scores[pos])
        resid = float(row.get(residual_col, np.nan)) if residual_available else np.nan

        if not residual_available:
            r_score = 0
        elif not np.isfinite(resid):
            r_score = 3
            hard_reasons.append(f"{residual_col}=missing")
        elif residual_hard_enabled and np.isfinite(resid_qhard) and resid > resid_qhard:
            r_score = 3
            hard_reasons.append(f"{residual_col} extreme outlier > q{residual_hard_quantile:.3f}")
        elif np.isfinite(resid_qsoft) and resid > resid_qsoft:
            r_score = 2
            notes.append(f"{residual_col} high")
        elif np.isfinite(resid_q75) and resid > resid_q75:
            r_score = 1
            notes.append(f"{residual_col} borderline")
        else:
            r_score = 0

        residual_scores.append(r_score)
        total += min(r_score, 2)
        total_scores.append(total)

        pheno = infer_phenotypes(row, r_score)
        phenotypes.append(";".join(pheno) if pheno else "none")

        severe_possible = has_severe_but_plausible_pattern(bp_label, pheno)
        if hard_reasons:
            category = "nonphysiologic"
        elif is_healthy_like(row, total, r_score):
            category = "healthy_like"
        elif total <= 6 and not severe_possible:
            category = "subhealthy_or_mild_pathology"
        else:
            category = "pathologic_possible"

        primary_phenotypes.append(select_primary_phenotype(category, pheno))
        categories.append(category)
        filter_pass.append(category != "nonphysiologic")
        hard_reason_text.append("; ".join(hard_reasons))
        note_text.append("; ".join(notes))

    df["wk_score_total"] = total_scores
    df["wk_score_residual"] = residual_scores
    df["wk_bp_category"] = bp_labels
    df["wk_category"] = categories
    df["wk_filter_pass"] = filter_pass
    df["wk_hard_reasons"] = hard_reason_text
    df["wk_soft_notes"] = note_text
    df["wk_phenotype_flags"] = phenotypes
    df["wk_primary_phenotype"] = primary_phenotypes

    thresholds = {
        "residual_q75": resid_q75,
        "residual_qsoft": resid_qsoft,
        "residual_qhard": resid_qhard,
        "residual_soft_quantile": residual_soft_quantile,
        "residual_hard_quantile": residual_hard_quantile,
        "residual_reference_n": resid_reference_n,
        "residual_hard_enabled": residual_hard_enabled,
        "residual_available": residual_available,
        "threshold_mode": "frozen_apply_only" if frozen_thresholds is not None else "fitted_from_input",
    }
    return df, thresholds


def select_primary_phenotype(category: str, phenotype_flags: list[str]) -> str:
    if category == "nonphysiologic":
        return "nonphysiologic"
    if category == "healthy_like":
        return "healthy_like"
    for phenotype in PHENOTYPE_ORDER:
        if phenotype in {"healthy_like", "nonphysiologic"}:
            continue
        if phenotype in phenotype_flags:
            return phenotype
    return category


def is_healthy_like(row: pd.Series, total_score: int, residual_score: int) -> bool:
    if total_score > 3 or residual_score > 1:
        return False
    return (
        float(row.get("SBP", np.inf)) < 130
        and float(row.get("DBP", np.inf)) < 85
        and 0.6 <= float(row.get("Rp_art_MAPflow", np.nan)) <= 1.2
        and 1.0 <= float(row.get("C_art_SVPP", np.nan)) <= 2.7
    )


def has_severe_but_plausible_pattern(bp_label: str, phenotype_flags: list[str]) -> bool:
    severe_bp = bp_label in {"stage2", "crisis", "hypotensive"}
    severe_flags = {
        "high_resistance_hypertension",
        "low_resistance_high_output",
        "low_output_high_afterload",
    }
    return severe_bp or any(flag in severe_flags for flag in phenotype_flags)


def infer_phenotypes(row: pd.Series, residual_score: int) -> list[str]:
    flags: list[str] = []
    c_art = float(row.get("C_art_SVPP", np.nan))
    rp = float(row.get("Rp_art_MAPflow", np.nan))
    zc = float(row.get("Zc_art_dPdQ", np.nan))
    pp = float(row.get("PP", np.nan))
    map_val = float(row.get("MAP", np.nan))
    sbp = float(row.get("SBP", np.nan))
    dbp = float(row.get("DBP", np.nan))
    co = float(row.get("CO", np.nan))

    stiff_signal = (
        (np.isfinite(c_art) and c_art < 0.7)
        or (np.isfinite(zc) and zc > 0.13)
        or (np.isfinite(pp) and pp > 70)
    )
    if stiff_signal:
        flags.append("stiff_artery_high_pulse_pressure")

    hypertensive_signal = (
        (np.isfinite(map_val) and map_val > 105)
        or (np.isfinite(sbp) and sbp >= 140)
        or (np.isfinite(dbp) and dbp >= 90)
    )
    if np.isfinite(rp) and rp > 1.2 and hypertensive_signal:
        flags.append("high_resistance_hypertension")

    high_afterload = (
        (np.isfinite(rp) and rp > 1.2)
        or (np.isfinite(map_val) and map_val > 90)
    )
    if np.isfinite(co) and co < 2.5 and high_afterload:
        flags.append("low_output_high_afterload")

    if np.isfinite(rp) and rp < 0.3 and np.isfinite(co) and co > 8.0:
        flags.append("low_resistance_high_output")

    if residual_score >= 2:
        flags.append("windkessel_residual_high")
    return flags


def phenotype_membership(row: pd.Series, phenotype: str) -> bool:
    if phenotype == "healthy_like":
        return row.get("wk_category") == "healthy_like"
    if phenotype == "nonphysiologic":
        return row.get("wk_category") == "nonphysiologic"
    flags = str(row.get("wk_phenotype_flags", ""))
    return phenotype in {part.strip() for part in flags.split(";") if part.strip()}


def select_representative_cases(scored: pd.DataFrame, per_phenotype: int = 1) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    feature_cols = [col for col in REPRESENTATIVE_FEATURE_COLUMNS if col in scored.columns]

    for phenotype in PHENOTYPE_ORDER:
        mask = scored.apply(lambda row: phenotype_membership(row, phenotype), axis=1)
        group = scored[mask].copy()
        if group.empty:
            continue

        if feature_cols:
            numeric = group[feature_cols].apply(pd.to_numeric, errors="coerce")
            center = numeric.median(numeric_only=True)
            spread = numeric.std(numeric_only=True).replace(0, np.nan).fillna(1.0)
            group["_selection_distance"] = (((numeric - center) / spread) ** 2).sum(axis=1, skipna=True)
            group = group.sort_values(["_selection_distance", "wk_score_total", "case_id"], kind="mergesort")
        else:
            group["_selection_distance"] = 0.0
            group = group.sort_values(["wk_score_total", "case_id"], kind="mergesort")

        for rank, (_, row) in enumerate(group.head(per_phenotype).iterrows(), start=1):
            out = {
                "phenotype": phenotype,
                "rank": rank,
                "case_id": row.get("case_id"),
                "wk_category": row.get("wk_category"),
                "wk_primary_phenotype": row.get("wk_primary_phenotype"),
                "wk_phenotype_flags": row.get("wk_phenotype_flags"),
                "wk_score_total": row.get("wk_score_total"),
                "selection_distance": row.get("_selection_distance", 0.0),
            }
            for col in feature_cols:
                out[col] = row.get(col)
            rows.append(out)

    return pd.DataFrame(rows)


def summarize_distribution(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        values = finite_series(df[col])
        if values.empty:
            continue
        rows.append(
            {
                "metric": col,
                "n": int(values.size),
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "p01": values.quantile(0.01),
                "p05": values.quantile(0.05),
                "p50": values.quantile(0.50),
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)


def bin_metric(metric: str, values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    if metric == "C_art_SVPP":
        return pd.cut(x, [-np.inf, 0.3, 1.0, 2.7, 4.0, np.inf], labels=["very_low", "low", "normal", "high", "very_high"])
    if metric == "Rp_art_MAPflow":
        return pd.cut(x, [-np.inf, 0.2, 0.6, 1.2, 3.0, np.inf], labels=["very_low", "low", "normal", "high", "very_high"])
    if metric == "Zc_art_dPdQ":
        return pd.cut(x, [-np.inf, 0.005, 0.035, 0.08, 0.25, np.inf], labels=["very_low", "low", "normal", "high", "very_high"])
    if metric == "wk_tau":
        return pd.cut(x, [-np.inf, 0.2, 0.5, 2.0, 3.0, np.inf], labels=["very_low", "low", "normal", "high", "very_high"])
    if metric == "CO":
        return pd.cut(x, [-np.inf, 2.5, 4.0, 8.0, 12.0, np.inf], labels=["very_low", "low", "normal", "high", "very_high"])
    if metric == "SBP":
        return pd.cut(x, [-np.inf, 90, 120, 130, 140, 180, np.inf], labels=["low", "normal", "elevated", "stage1", "stage2", "crisis"])
    return pd.qcut(x.rank(method="first"), 5, labels=["q1", "q2", "q3", "q4", "q5"])


def normalized_entropy(labels: pd.Series) -> float:
    counts = labels.dropna().value_counts()
    counts = counts[counts > 0]
    if counts.empty or len(counts) == 1:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / math.log(len(counts)))


def edge_share(labels: pd.Series) -> float:
    values = labels.dropna().astype(str)
    if values.empty:
        return np.nan
    edge_labels = {"very_low", "very_high", "crisis"}
    return float(values.isin(edge_labels).mean())


def balance_table(before: pd.DataFrame, after: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        if metric not in before.columns:
            continue
        before_bins = bin_metric(metric, before[metric])
        after_bins = bin_metric(metric, after[metric]) if not after.empty else pd.Series(dtype="category")
        rows.append(
            {
                "metric": metric,
                "entropy_before": normalized_entropy(before_bins),
                "entropy_after": normalized_entropy(after_bins),
                "edge_share_before": edge_share(before_bins),
                "edge_share_after": edge_share(after_bins),
                "n_before": int(before_bins.notna().sum()),
                "n_after": int(after_bins.notna().sum()),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["edge_share_delta"] = out["edge_share_after"] - out["edge_share_before"]
        out["entropy_delta"] = out["entropy_after"] - out["entropy_before"]
    return out


def write_report(
    out_path: Path,
    scored: pd.DataFrame,
    filtered: pd.DataFrame,
    representatives: pd.DataFrame,
    thresholds: dict[str, float],
    summary_before: pd.DataFrame,
    summary_after: pd.DataFrame,
    balance: pd.DataFrame,
) -> None:
    category_counts = scored["wk_category"].value_counts().to_dict()
    hard_counts = count_reasons(scored.loc[~scored["wk_filter_pass"], "wk_hard_reasons"])
    hard_metric_counts = count_reason_metrics(scored.loc[~scored["wk_filter_pass"], "wk_hard_reasons"])
    pass_rate = 100 * len(filtered) / max(len(scored), 1)
    comparison_lines = build_comparison_narrative(scored, filtered, balance)
    existing_label_table = existing_label_comparison(scored)

    lines = [
        "# Windkessel-Based Multivariate Scoring Report",
        "",
        "## Summary",
        "",
            f"- Input cases: {len(scored):,}",
            f"- Filter-passing cases: {len(filtered):,} ({pass_rate:.1f}%)",
            f"- Removed as nonphysiologic: {len(scored) - len(filtered):,}",
            f"- Scoring mode: {'waveform + summary' if thresholds['residual_available'] else 'summary-level only'}",
            "",
        "## Category Counts",
        "",
        "| Category | Count | Percent |",
        "|---|---:|---:|",
    ]
    for category, count in category_counts.items():
        lines.append(f"| {category} | {count:,} | {100 * count / max(len(scored), 1):.1f}% |")

    lines.extend(
        [
            "",
            "## Top Hard-Rejection Reasons",
            "",
            "Aggregated by metric:",
            "",
            "| Metric | Count |",
            "|---|---:|",
        ]
    )
    for metric, count in hard_metric_counts.most_common(20):
        lines.append(f"| {metric} | {count:,} |")

    lines.extend(
        [
            "",
            "Representative exact examples:",
            "",
            "| Reason | Count |",
            "|---|---:|",
        ]
    )
    for reason, count in hard_counts.most_common(20):
        lines.append(f"| {reason} | {count:,} |")

    lines.extend(
        [
            "",
            "## Residual Thresholds",
            "",
            "Residual thresholds are empirical QC thresholds, not disease thresholds.",
            "",
            f"- 75th percentile: {thresholds['residual_q75']:.6g}",
            f"- soft threshold q{thresholds['residual_soft_quantile']:.3f}: {thresholds['residual_qsoft']:.6g}",
            f"- hard outlier threshold q{thresholds['residual_hard_quantile']:.3f}: {thresholds['residual_qhard']:.6g}",
            f"- residual reference n: {int(thresholds['residual_reference_n'])}",
            f"- residual hard rejection enabled: {bool(thresholds['residual_hard_enabled'])}",
            f"- residual available: {bool(thresholds['residual_available'])}",
            "",
            "When residual is unavailable, the scorer still uses C=SV/PP, Rp=MAP/flow, tau=Rp*C, BP, CO, SV, and EF. Zc/residual-specific conclusions should be deferred until waveform parquet files are available.",
            "",
            "## Existing Single-Metric Label Comparison",
            "",
            existing_label_table,
            "",
            "## Phenotype Representatives",
            "",
            "These rows are representative cases near each phenotype's feature-space center, not worst-case outliers.",
            "",
            representative_table(representatives),
            "",
            "## Pre/Post Distribution Summary",
            "",
            "### Before Filtering",
            "",
            dataframe_to_markdown(summary_before),
            "",
            "### After Filtering",
            "",
            dataframe_to_markdown(summary_after),
            "",
            "## Distribution Balance Check",
            "",
            "Negative edge_share_delta means the filter reduced extreme-bin share.",
            "The goal is not to force a uniform cohort or delete disease states; the goal is to reduce nonphysiologic extremes while preserving plausible pathology.",
            "",
            dataframe_to_markdown(balance) if not balance.empty else "No balance metrics available.",
            "",
            "## Pre/Post Comparison Narrative",
            "",
            *comparison_lines,
            "",
            "## Threshold Rationale",
            "",
            "- C_art_SVPP follows the SV/PP total arterial compliance proxy used in Windkessel literature.",
            "- Rp_art_MAPflow uses MAP divided by mean aortic inflow, matching the 2E Windkessel resistance unit mmHg*s/mL.",
            "- Zc_art_dPdQ is treated as a characteristic-impedance proxy and scored with broad in-silico human ranges.",
            "- WK residual is used only as a physics-consistency QC outlier score; it is not interpreted as health status.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")


def representative_table(representatives: pd.DataFrame) -> str:
    if representatives.empty:
        return "_No phenotype representatives were selected._"
    cols = [
        "phenotype",
        "case_id",
        "wk_category",
        "wk_score_total",
        "MAP",
        "PP",
        "CO",
        "C_art_SVPP",
        "Rp_art_MAPflow",
        "WK2E_resid_nrmse",
    ]
    present = [col for col in cols if col in representatives.columns]
    return dataframe_to_markdown(representatives[present])


def existing_label_comparison(scored: pd.DataFrame) -> str:
    if "label" not in scored.columns:
        return "_No existing `label` column found._"
    cross = pd.crosstab(scored["label"], scored["wk_category"], margins=True)
    cross_pct = pd.crosstab(scored["label"], scored["wk_category"], normalize="index") * 100
    lines = [
        "Counts:",
        "",
        dataframe_to_markdown(cross.reset_index()),
        "",
        "Row percentages:",
        "",
        dataframe_to_markdown(cross_pct.round(1).reset_index()),
    ]
    return "\n".join(lines)


def build_comparison_narrative(scored: pd.DataFrame, filtered: pd.DataFrame, balance: pd.DataFrame) -> list[str]:
    removed = len(scored) - len(filtered)
    removed_pct = 100 * removed / max(len(scored), 1)
    lines = [
        f"- The Windkessel filter removed {removed:,} of {len(scored):,} cases ({removed_pct:.1f}%).",
        "- Removed cases are limited to the `nonphysiologic` category; `pathologic_possible` cases are intentionally retained.",
    ]
    if "label" in scored.columns:
        removed_by_label = scored.loc[~scored["wk_filter_pass"], "label"].value_counts()
        if not removed_by_label.empty:
            bits = [f"{label}: {count:,}" for label, count in removed_by_label.items()]
            lines.append("- Removed cases by existing single-metric label: " + "; ".join(bits) + ".")

    if not balance.empty:
        improved = balance[balance["edge_share_delta"] < -0.01].sort_values("edge_share_delta")
        worsened = balance[balance["edge_share_delta"] > 0.01].sort_values("edge_share_delta", ascending=False)
        unchanged = balance[balance["edge_share_delta"].abs() <= 0.01]

        if not improved.empty:
            bits = [
                f"{row.metric}: {row.edge_share_before:.1%} -> {row.edge_share_after:.1%}"
                for row in improved.itertuples(index=False)
            ]
            lines.append("- Extreme-bin share decreased for: " + "; ".join(bits) + ".")
        else:
            lines.append("- No metric showed a large decrease in extreme-bin share; inspect hard-rejection reasons to see whether filtering was dominated by a small set of impossible combinations.")

        if not worsened.empty:
            bits = [
                f"{row.metric}: {row.edge_share_before:.1%} -> {row.edge_share_after:.1%}"
                for row in worsened.itertuples(index=False)
            ]
            lines.append("- Some retained cohorts show higher extreme-bin share for: " + "; ".join(bits) + ". This can happen when impossible cases are removed from the denominator while plausible disease cases are preserved.")

        if not unchanged.empty:
            lines.append(f"- {len(unchanged)} tracked metrics changed by <=1 percentage point in extreme-bin share.")

        entropy_improved = balance[balance["entropy_delta"] > 0.01]
        entropy_lower = balance[balance["entropy_delta"] < -0.01]
        if not entropy_improved.empty:
            bits = [
                f"{row.metric}: {row.entropy_before:.2f} -> {row.entropy_after:.2f}"
                for row in entropy_improved.itertuples(index=False)
            ]
            lines.append("- Bin entropy increased for: " + "; ".join(bits) + ", suggesting less concentration in one bin.")
        if not entropy_lower.empty:
            bits = [
                f"{row.metric}: {row.entropy_before:.2f} -> {row.entropy_after:.2f}"
                for row in entropy_lower.itertuples(index=False)
            ]
            lines.append("- Bin entropy decreased for: " + "; ".join(bits) + ". This is acceptable if the removed cases were nonphysiologic extremes rather than valid rare phenotypes.")

    category_counts = scored["wk_category"].value_counts()
    kept_pathology = int((filtered["wk_category"] == "pathologic_possible").sum()) if not filtered.empty else 0
    kept_subhealthy = int((filtered["wk_category"] == "subhealthy_or_mild_pathology").sum()) if not filtered.empty else 0
    lines.append(
        f"- Plausible abnormal physiology retained: {kept_subhealthy:,} subhealthy/mild-pathology cases and {kept_pathology:,} pathologic-possible cases."
    )
    if "nonphysiologic" in category_counts:
        lines.append(
            f"- Nonphysiologic cases before filtering: {int(category_counts['nonphysiologic']):,}; after filtering: 0 by construction."
        )
    lines.append("- Interpretation rule: improvement is strongest when nonphysiologic count and extreme-bin shares fall without collapsing the retained cohort into only healthy-like cases.")
    return lines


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
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def count_reasons(reason_series: pd.Series) -> Counter:
    counter: Counter[str] = Counter()
    for text in reason_series.dropna().astype(str):
        for reason in [part.strip() for part in text.split(";") if part.strip()]:
            counter[reason] += 1
    return counter


def count_reason_metrics(reason_series: pd.Series) -> Counter:
    counter: Counter[str] = Counter()
    for text in reason_series.dropna().astype(str):
        for reason in [part.strip() for part in text.split(";") if part.strip()]:
            if reason.startswith("BP outside hard plausible range"):
                metric = "BP outside hard plausible range"
            elif reason.startswith("SBP<=DBP"):
                metric = "SBP<=DBP"
            else:
                metric = reason.split("=", 1)[0].strip()
            if metric.endswith(" outside hard") or metric.endswith(" missing"):
                metric = metric.split()[0]
            counter[metric] += 1
    return counter


def plot_outputs(
    scored: pd.DataFrame,
    filtered: pd.DataFrame,
    balance: pd.DataFrame,
    representatives: pd.DataFrame,
    dataset_root: Path,
    out_dir: Path,
) -> None:
    if plt is None:
        print("matplotlib is not installed; skipping plot generation.")
        return
    plot_pre_post_histograms(scored, filtered, out_dir / "windkessel_pre_post_distributions.png")
    plot_category_counts(scored, filtered, out_dir / "windkessel_category_counts.png")
    plot_qc_scatter(scored, out_dir / "windkessel_qc_scatter.png")
    plot_balance(balance, out_dir / "windkessel_balance_metrics.png")
    plot_representative_waveforms(
        representatives,
        dataset_root,
        out_dir / "windkessel_representative_waveforms.png",
    )


def plot_pre_post_histograms(before: pd.DataFrame, after: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        "SBP",
        "PP",
        "CO",
        "C_art_SVPP",
        "Rp_art_MAPflow",
        "Zc_art_dPdQ",
        "wk_tau",
        "WK2E_resid_nrmse",
    ]
    metrics = [m for m in metrics if m in before.columns]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        b = finite_series(before[metric])
        a = finite_series(after[metric]) if metric in after.columns else pd.Series(dtype=float)
        if b.empty:
            ax.axis("off")
            continue
        lo, hi = b.quantile([0.005, 0.995])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = b.min(), b.max()
        bins = np.linspace(lo, hi, 36)
        ax.hist(b.clip(lo, hi), bins=bins, alpha=0.45, label="before", color="#6b7280")
        if not a.empty:
            ax.hist(a.clip(lo, hi), bins=bins, alpha=0.55, label="after", color="#2563eb")
        ax.set_title(metric)
        ax.grid(True, alpha=0.25)
    for ax in axes[len(metrics) :]:
        ax.axis("off")
    axes[0].legend(loc="best")
    fig.suptitle("Pre/Post Windkessel Filter Distributions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_category_counts(before: pd.DataFrame, after: pd.DataFrame, out_path: Path) -> None:
    categories = ["healthy_like", "subhealthy_or_mild_pathology", "pathologic_possible", "nonphysiologic"]
    before_counts = before["wk_category"].value_counts().reindex(categories, fill_value=0)
    after_counts = after["wk_category"].value_counts().reindex(categories, fill_value=0)
    x = np.arange(len(categories))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, before_counts.values, width=width, label="before", color="#6b7280")
    ax.bar(x + width / 2, after_counts.values, width=width, label="after", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_ylabel("Cases")
    ax.set_title("Health/Plausibility Categories Before vs After Filtering")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_qc_scatter(scored: pd.DataFrame, out_path: Path) -> None:
    if not {"C_art_SVPP", "Rp_art_MAPflow", "wk_score_total"}.issubset(scored.columns):
        return
    colors = {
        "healthy_like": "#16a34a",
        "subhealthy_or_mild_pathology": "#f59e0b",
        "pathologic_possible": "#dc2626",
        "nonphysiologic": "#111827",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for category, group in scored.groupby("wk_category"):
        color = colors.get(category, "#6b7280")
        axes[0].scatter(
            group["C_art_SVPP"],
            group["Rp_art_MAPflow"],
            s=10,
            alpha=0.45,
            label=category,
            color=color,
        )
        if "WK2E_resid_nrmse" in group.columns:
            axes[1].scatter(
                group["wk_score_total"],
                group["WK2E_resid_nrmse"],
                s=10,
                alpha=0.45,
                label=category,
                color=color,
            )
        else:
            axes[1].scatter(
                group["wk_score_total"],
                group["Rp_art_MAPflow"],
                s=10,
                alpha=0.45,
                label=category,
                color=color,
            )
    axes[0].set_xlabel("C=SV/PP (mL/mmHg)")
    axes[0].set_ylabel("Rp=MAP/mean(Qao) (mmHg*s/mL)")
    axes[0].set_title("Compliance vs Resistance")
    axes[1].set_xlabel("Total multivariate score")
    if "WK2E_resid_nrmse" in scored.columns:
        axes[1].set_ylabel("2E Windkessel residual NRMSE")
        axes[1].set_title("Score vs Physics-Consistency Residual")
    else:
        axes[1].set_ylabel("Rp=MAP/mean(Qao) (mmHg*s/mL)")
        axes[1].set_title("Score vs Resistance Proxy")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_balance(balance: pd.DataFrame, out_path: Path) -> None:
    if balance.empty:
        return
    x = np.arange(len(balance))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(x - 0.2, balance["edge_share_before"], width=0.4, label="before", color="#6b7280")
    axes[0].bar(x + 0.2, balance["edge_share_after"], width=0.4, label="after", color="#2563eb")
    axes[0].set_title("Extreme-bin share")
    axes[0].set_ylabel("Share")
    axes[1].bar(x - 0.2, balance["entropy_before"], width=0.4, label="before", color="#6b7280")
    axes[1].bar(x + 0.2, balance["entropy_after"], width=0.4, label="after", color="#2563eb")
    axes[1].set_title("Normalized bin entropy")
    axes[1].set_ylabel("Entropy")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(balance["metric"], rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_representative_waveforms(representatives: pd.DataFrame, dataset_root: Path, out_path: Path) -> None:
    if representatives.empty:
        return
    timeseries_dir = dataset_root / "timeseries"
    if not timeseries_dir.exists():
        print(f"No timeseries directory at {timeseries_dir}; skipping representative waveform panel.")
        return

    plot_rows = []
    for _, row in representatives.iterrows():
        case_label = case_id_to_label(row.get("case_id", ""))
        ts_path = timeseries_dir / f"{case_label}_timeseries.parquet"
        if not ts_path.exists():
            continue
        try:
            ts = pd.read_parquet(ts_path, columns=["time", "P_sas", "Q_ao"])
        except Exception as exc:  # noqa: BLE001
            print(f"Could not read {ts_path}: {exc}")
            continue
        plot_rows.append((str(row.get("phenotype", "")), case_label, ts))

    if not plot_rows:
        print("No representative waveform parquet files found; skipping waveform panel.")
        return

    max_rows = min(len(plot_rows), len(PHENOTYPE_ORDER))
    fig, axes = plt.subplots(max_rows, 2, figsize=(12, max(3.0 * max_rows, 4.0)), squeeze=False)
    for ax_row, (phenotype, case_label, ts) in zip(axes, plot_rows[:max_rows]):
        t = ts["time"].to_numpy(dtype=float)
        ax_row[0].plot(t, ts["P_sas"].to_numpy(dtype=float), color="#2563eb", linewidth=1.2)
        ax_row[0].set_title(f"{phenotype}: {case_label} P_sas")
        ax_row[0].set_ylabel("mmHg")
        ax_row[1].plot(t, ts["Q_ao"].to_numpy(dtype=float), color="#16a34a", linewidth=1.2)
        ax_row[1].set_title(f"{phenotype}: {case_label} Q_ao")
        ax_row[1].set_ylabel("mL/s")
        for ax in ax_row:
            ax.set_xlabel("time (s)")
            ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Batch output directory containing cases.csv and optional timeseries/.",
    )
    parser.add_argument(
        "--cases-csv",
        type=Path,
        default=None,
        help="Explicit cases.csv path. Defaults to <dataset-root>/cases.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <dataset-root>/windkessel_scoring.",
    )
    parser.add_argument("--residual-soft-quantile", type=float, default=0.95)
    parser.add_argument("--residual-hard-quantile", type=float, default=0.995)
    parser.add_argument("--representatives-per-phenotype", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    cases_csv = args.cases_csv.resolve() if args.cases_csv else dataset_root / "cases.csv"
    output_dir = args.output_dir.resolve() if args.output_dir else dataset_root / "windkessel_scoring"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not cases_csv.exists():
        raise FileNotFoundError(f"cases.csv not found: {cases_csv}")

    df = pd.read_csv(cases_csv)
    df = add_or_compute_windkessel_diagnostics(df, dataset_root)
    scored, thresholds = score_cases(
        df,
        residual_soft_quantile=args.residual_soft_quantile,
        residual_hard_quantile=args.residual_hard_quantile,
    )
    filtered = scored[scored["wk_filter_pass"]].copy()
    representatives = select_representative_cases(
        scored,
        per_phenotype=max(int(args.representatives_per_phenotype), 1),
    )

    summary_metrics = [
        "SBP",
        "DBP",
        "MAP",
        "PP",
        "CO",
        "SV_lv",
        "EF_lv",
        "C_art_SVPP",
        "Rp_art_MAPflow",
        "Zc_art_dPdQ",
        "wk_tau",
        "WK2E_resid_nrmse",
    ]
    summary_before = summarize_distribution(scored, summary_metrics)
    summary_after = summarize_distribution(filtered, summary_metrics)
    balance = balance_table(scored, filtered, ["SBP", "CO", "C_art_SVPP", "Rp_art_MAPflow", "Zc_art_dPdQ", "wk_tau"])

    scored_path = output_dir / "cases_windkessel_scored.csv"
    filtered_path = output_dir / "cases_windkessel_filtered.csv"
    representatives_path = output_dir / "windkessel_representative_cases.csv"
    balance_path = output_dir / "windkessel_balance_metrics.csv"
    report_path = output_dir / "windkessel_filter_report.md"
    scored.to_csv(scored_path, index=False)
    filtered.to_csv(filtered_path, index=False)
    representatives.to_csv(representatives_path, index=False)
    balance.to_csv(balance_path, index=False)
    write_report(report_path, scored, filtered, representatives, thresholds, summary_before, summary_after, balance)
    plot_outputs(scored, filtered, balance, representatives, dataset_root, output_dir)

    print("Windkessel scoring complete")
    print(f"  scored:   {scored_path}")
    print(f"  filtered: {filtered_path}")
    print(f"  reps:     {representatives_path}")
    print(f"  report:   {report_path}")
    print(f"  kept:     {len(filtered):,}/{len(scored):,} ({100 * len(filtered) / max(len(scored), 1):.1f}%)")


if __name__ == "__main__":
    main()
