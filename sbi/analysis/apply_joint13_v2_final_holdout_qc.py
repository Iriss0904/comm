#!/usr/bin/env python3
"""Apply frozen cohort QC to a completed Joint13 v2 MATLAB holdout run.

No threshold is estimated from the final holdout.  Every registered request
row receives one disposition: eligible, solver failure, output corruption, or
frozen-QC rejection with its explicit reason.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generate_data.analysis.score_windkessel_cases import score_cases


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_fresh(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing artifact: {path}")


def local_path(value: object) -> Path | None:
    """Resolve a catalog path written by Windows MATLAB back into this WSL repo."""
    if not isinstance(value, str) or not value:
        return None
    candidate = Path(value)
    if candidate.is_file():
        return candidate
    text = value.replace("\\", "/")
    lower = text.lower()
    prefix = "//wsl.localhost/ubuntu/"
    if lower.startswith(prefix):
        return Path("/") / text[len(prefix):]
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--frozen-thresholds", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=6500)
    args = parser.parse_args()
    status_path = args.raw_root / "request_status.csv"
    catalog_path = args.catalog_path or args.raw_root / "case_catalog.csv"
    if not status_path.is_file() or not catalog_path.is_file():
        raise SystemExit("raw run is missing request_status.csv or case_catalog.csv")
    if not args.frozen_thresholds.is_file():
        raise SystemExit(f"frozen thresholds are missing: {args.frozen_thresholds}")
    frozen_artifact = json.loads(args.frozen_thresholds.read_text(encoding="utf-8"))
    if frozen_artifact.get("status") != "frozen_from_preexisting_train_cohort":
        raise SystemExit("threshold artifact is not a frozen pre-existing-cohort contract")
    status = pd.read_csv(status_path)
    catalog = pd.read_csv(catalog_path)
    if len(status) != args.expected_rows or status.request_row_id.nunique() != args.expected_rows:
        raise SystemExit(
            f"raw run is incomplete or duplicated: rows={len(status)} unique={status.request_row_id.nunique()} expected={args.expected_rows}"
        )
    expected_ids = set(range(1, args.expected_rows + 1))
    if set(status.request_row_id) != expected_ids:
        raise SystemExit("raw run request_row_id coverage is not exactly 1..expected_rows")

    output_paths = {
        "mapping": args.output_root / "request_case_mapping.parquet",
        "dispositions": args.output_root / "failure_and_rejection_reasons.parquet",
        "eligible": args.output_root / "eligible_manifest.parquet",
        "audit": args.output_root / "dataset_audit.json",
    }
    for path in output_paths.values():
        require_fresh(path)
    args.output_root.mkdir(parents=True, exist_ok=True)

    successes = status[status.status.eq("success")].copy()
    mapping = successes.merge(catalog, on=["request_row_id", "case_id"], how="left", validate="one_to_one")
    mapping["metrics_readable"] = False
    mapping["integrity_reason"] = ""
    metric_rows: list[pd.DataFrame] = []
    good_positions: list[int] = []
    for index, row in mapping.iterrows():
        metric_path = local_path(row.metrics_ref)
        if metric_path is None or not metric_path.is_file():
            mapping.at[index, "integrity_reason"] = "missing_metrics_parquet"
            continue
        try:
            metric = pd.read_parquet(metric_path)
            if len(metric) != 1:
                raise ValueError(f"expected one metric row, got {len(metric)}")
            numeric = metric.select_dtypes(include=[np.number]).to_numpy()
            if not np.isfinite(numeric).all():
                raise ValueError("nonfinite_numeric_metric")
        except Exception as exc:  # recorded per request instead of silently dropped
            mapping.at[index, "integrity_reason"] = f"metrics_corrupt:{type(exc).__name__}:{exc}"
            continue
        metric_rows.append(metric.reset_index(drop=True))
        good_positions.append(index)
        mapping.at[index, "metrics_readable"] = True

    decisions = status.loc[:, ["request_row_id", "case_id", "status", "error"]].copy()
    decisions["decision"] = np.where(decisions.status.eq("success"), "pending_integrity", "solver_failure")
    decisions["reason"] = np.where(decisions.status.eq("success"), "", decisions.error.fillna("solver_failure"))
    if metric_rows:
        metrics = pd.concat(metric_rows, ignore_index=True)
        scored, applied_thresholds = score_cases(
            metrics,
            residual_col=frozen_artifact["residual_column"],
            frozen_thresholds=frozen_artifact["thresholds"],
        )
        if applied_thresholds["threshold_mode"] != "frozen_apply_only":
            raise RuntimeError("QC attempted to fit thresholds on final holdout")
        scored.insert(0, "request_row_id", mapping.loc[good_positions, "request_row_id"].to_numpy())
        scored.insert(1, "case_id_mapping", mapping.loc[good_positions, "case_id"].to_numpy())
        if not np.array_equal(scored.case_id.astype(str).to_numpy(), scored.case_id_mapping.astype(str).to_numpy()):
            raise RuntimeError("metrics case_id does not match catalog case_id")
        eligible_ids = set(scored.loc[scored.wk_filter_pass, "request_row_id"].astype(int))
        rejected = scored.loc[~scored.wk_filter_pass, ["request_row_id", "wk_hard_reasons"]]
        for _, row in rejected.iterrows():
            mask = decisions.request_row_id.eq(int(row.request_row_id))
            decisions.loc[mask, ["decision", "reason"]] = ["frozen_qc_rejection", row.wk_hard_reasons]
        eligible = mapping[mapping.request_row_id.isin(eligible_ids)].merge(
            scored.drop(columns=["case_id_mapping"]), on="request_row_id", how="inner", validate="one_to_one"
        )
    else:
        scored = pd.DataFrame()
        applied_thresholds = {"threshold_mode": "frozen_apply_only"}
        eligible_ids = set()
        eligible = pd.DataFrame()

    unreadable = mapping.loc[~mapping.metrics_readable, ["request_row_id", "integrity_reason"]]
    for _, row in unreadable.iterrows():
        mask = decisions.request_row_id.eq(int(row.request_row_id))
        decisions.loc[mask, ["decision", "reason"]] = ["output_corruption", row.integrity_reason]
    decisions.loc[decisions.request_row_id.isin(eligible_ids), ["decision", "reason"]] = ["eligible", ""]
    if decisions.decision.eq("pending_integrity").any():
        raise RuntimeError("one or more successful rows lacked a final QC disposition")

    mapping.to_parquet(output_paths["mapping"], index=False)
    decisions.to_parquet(output_paths["dispositions"], index=False)
    eligible.to_parquet(output_paths["eligible"], index=False)
    audit = {
        "status": "final_holdout_qc_complete_metrics_sealed",
        "raw_root": str(args.raw_root),
        "raw_status_sha256": sha256(status_path),
        "frozen_thresholds": str(args.frozen_thresholds),
        "frozen_thresholds_sha256": sha256(args.frozen_thresholds),
        "threshold_mode": applied_thresholds["threshold_mode"],
        "expected_request_rows": args.expected_rows,
        "disposition_counts": {str(key): int(value) for key, value in decisions.decision.value_counts().items()},
        "eligible_cases": int(len(eligible)),
        "metrics_scored": int(len(scored)),
        "model_metrics_generated": False,
    }
    output_paths["audit"].write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
