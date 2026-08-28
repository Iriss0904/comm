#!/usr/bin/env python3
"""Freeze Windkessel QC residual thresholds from the pre-existing 25k cohort.

This command intentionally accepts only a historical/reference cohort.  The
result is an immutable input to final-holdout QC; it never reads final-holdout
simulator outputs and therefore cannot tune thresholds on the holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--residual-column", default="WK2E_resid_nrmse")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite frozen threshold artifact: {args.output}")
    if not args.reference_cases.is_file():
        raise SystemExit(f"reference cohort is missing: {args.reference_cases}")
    frame = pd.read_csv(args.reference_cases)
    _, thresholds = score_cases(frame, residual_col=args.residual_column)
    if thresholds["threshold_mode"] != "fitted_from_input":
        raise RuntimeError("reference threshold fit unexpectedly used a frozen mode")
    artifact = {
        "status": "frozen_from_preexisting_train_cohort",
        "purpose": "apply_only_final_holdout_windkessel_qc",
        "reference_cases": str(args.reference_cases),
        "reference_cases_sha256": sha256(args.reference_cases),
        "reference_rows": int(len(frame)),
        "residual_column": args.residual_column,
        "thresholds": thresholds,
        "prohibited": [
            "refit_on_final_holdout",
            "relax_using_final_holdout_model_metrics",
            "replace_with_final_holdout_quantiles",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2)
        handle.write("\n")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
