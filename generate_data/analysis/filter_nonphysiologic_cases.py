#!/usr/bin/env python3
"""Score a batch and remove only cases classified as nonphysiologic.

The default mode is a dry run. It writes an audit bundle containing the full
scores and a deletion manifest, but it does not modify the dataset. Pass
``--execute`` to atomically filter case-index tables and permanently delete the
matching per-case metadata, metrics, timeseries, and waveform files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

from score_windkessel_cases import add_or_compute_windkessel_diagnostics, score_cases


CASE_FILE_RE = re.compile(r"^(case_\d+)(?:_(?:metadata|metrics|timeseries|waveform))?\.[^.]+$")
PER_CASE_DIRS = ("metadata", "metrics", "timeseries", "waveform", "waveforms")
INDEX_TABLES = (
    "cases.csv",
    "cases_expansion.csv",
    "sim_runs_catalog.parquet",
    "sim_runs_catalog_expansion.parquet",
)


def normalize_case_id(value: object) -> str:
    text = str(value).strip()
    if text.startswith("case_"):
        suffix = text.removeprefix("case_")
        return f"case_{int(suffix):04d}" if suffix.isdigit() else text
    try:
        return f"case_{int(float(text)):04d}"
    except (TypeError, ValueError):
        raise ValueError(f"Invalid case_id: {value!r}") from None


def case_id_from_path(path: Path) -> str | None:
    match = CASE_FILE_RE.match(path.name)
    return normalize_case_id(match.group(1)) if match else None


def discover_case_files(dataset_root: Path, rejected_ids: set[str]) -> list[Path]:
    matched: list[Path] = []
    for dirname in PER_CASE_DIRS:
        directory = dataset_root / dirname
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            case_id = case_id_from_path(path)
            if case_id in rejected_ids:
                matched.append(path)
    return sorted(matched)


def read_index_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported index table: {path}")


def write_index_table(df: pd.DataFrame, path: Path) -> None:
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported index table: {path}")


def filtered_index_tables(
    dataset_root: Path,
    rejected_ids: set[str],
) -> tuple[dict[Path, pd.DataFrame], list[dict[str, object]]]:
    replacements: dict[Path, pd.DataFrame] = {}
    summaries: list[dict[str, object]] = []
    for name in INDEX_TABLES:
        path = dataset_root / name
        if not path.exists():
            continue
        df = read_index_table(path)
        if "case_id" not in df.columns:
            raise ValueError(f"{path} has no case_id column")
        normalized = df["case_id"].map(normalize_case_id)
        remove_mask = normalized.isin(rejected_ids)
        filtered = df.loc[~remove_mask].copy()
        replacements[path] = filtered
        summaries.append(
            {
                "table": name,
                "rows_before": int(len(df)),
                "rows_removed": int(remove_mask.sum()),
                "rows_after": int(len(filtered)),
            }
        )
    return replacements, summaries


def prepare_atomic_replacements(replacements: dict[Path, pd.DataFrame]) -> dict[Path, Path]:
    temporary_paths: dict[Path, Path] = {}
    try:
        for destination, df in replacements.items():
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{destination.stem}.filtered.",
                suffix=destination.suffix,
                dir=destination.parent,
            )
            os.close(fd)
            temp_path = Path(temp_name)
            write_index_table(df, temp_path)
            check = read_index_table(temp_path)
            if len(check) != len(df):
                raise RuntimeError(f"Row-count verification failed for {destination}")
            temporary_paths[destination] = temp_path
    except Exception:
        for temp_path in temporary_paths.values():
            temp_path.unlink(missing_ok=True)
        raise
    return temporary_paths


def write_audit(
    audit_dir: Path,
    scored: pd.DataFrame,
    rejected: pd.DataFrame,
    case_files: list[Path],
    table_summaries: list[dict[str, object]],
    dataset_root: Path,
    execute: bool,
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(audit_dir / "cases_windkessel_scored.csv", index=False)
    rejected.to_csv(audit_dir / "nonphysiologic_cases.csv", index=False)
    relative_files = [str(path.relative_to(dataset_root)) for path in case_files]
    (audit_dir / "files_to_delete.txt").write_text(
        "\n".join(relative_files) + ("\n" if relative_files else "")
    )
    summary = {
        "dataset_root": str(dataset_root),
        "mode": "execute" if execute else "dry-run",
        "input_cases": int(len(scored)),
        "nonphysiologic_cases": int(len(rejected)),
        "kept_cases": int(len(scored) - len(rejected)),
        "per_case_files_to_delete": int(len(case_files)),
        "bytes_to_delete": int(sum(path.stat().st_size for path in case_files)),
        "index_tables": table_summaries,
    }
    (audit_dir / "filter_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )


def score_dataset(dataset_root: Path, scored_csv: Path | None) -> pd.DataFrame:
    if scored_csv is not None:
        scored = pd.read_csv(scored_csv)
        required = {"case_id", "wk_category", "wk_filter_pass", "wk_hard_reasons"}
        missing = required.difference(scored.columns)
        if missing:
            raise ValueError(f"Scored CSV is missing columns: {sorted(missing)}")
        return scored

    cases_path = dataset_root / "cases.csv"
    if not cases_path.exists():
        raise FileNotFoundError(f"cases.csv not found: {cases_path}")
    cases = pd.read_csv(cases_path)
    diagnosed = add_or_compute_windkessel_diagnostics(cases, dataset_root)
    scored, _ = score_cases(diagnosed)
    return scored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=None,
        help="Defaults to <dataset-root-parent>/<dataset-name>_nonphysiologic_filter_audit.",
    )
    parser.add_argument(
        "--scored-csv",
        type=Path,
        default=None,
        help="Reuse a prior cases_windkessel_scored.csv instead of rescoring waveforms.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Permanently filter index tables and delete matching per-case files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    audit_dir = (
        args.audit_dir.resolve()
        if args.audit_dir
        else dataset_root.parent / f"{dataset_root.name}_nonphysiologic_filter_audit"
    )
    scored_csv = args.scored_csv.resolve() if args.scored_csv else None

    scored = score_dataset(dataset_root, scored_csv)
    scored_case_ids = scored["case_id"].map(normalize_case_id)
    if scored_case_ids.duplicated().any():
        duplicates = scored_case_ids[scored_case_ids.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate case IDs in scoring input: {duplicates[:10]}")

    rejected_mask = scored["wk_category"].eq("nonphysiologic")
    rejected = scored.loc[rejected_mask].copy()
    rejected_ids = set(scored_case_ids.loc[rejected_mask])
    case_files = discover_case_files(dataset_root, rejected_ids)
    replacements, table_summaries = filtered_index_tables(dataset_root, rejected_ids)

    missing_primary_ids = rejected_ids.difference(
        set(read_index_table(dataset_root / "cases.csv")["case_id"].map(normalize_case_id))
    )
    if missing_primary_ids:
        raise ValueError(
            f"{len(missing_primary_ids)} rejected IDs are absent from cases.csv; refusing to delete"
        )

    write_audit(
        audit_dir,
        scored,
        rejected,
        case_files,
        table_summaries,
        dataset_root,
        args.execute,
    )

    print(f"Scored cases:          {len(scored):,}")
    print(f"Nonphysiologic cases:  {len(rejected):,}")
    print(f"Per-case files:        {len(case_files):,}")
    print(f"Bytes to delete:       {sum(path.stat().st_size for path in case_files):,}")
    for summary in table_summaries:
        print(
            f"  {summary['table']}: {summary['rows_before']:,} -> "
            f"{summary['rows_after']:,} ({summary['rows_removed']:,} removed)"
        )
    print(f"Audit directory:       {audit_dir}")

    if not args.execute:
        print("Dry run only; no dataset files were changed.")
        return

    temporary_paths = prepare_atomic_replacements(replacements)
    try:
        for path in case_files:
            path.unlink()
        for destination, temp_path in temporary_paths.items():
            os.replace(temp_path, destination)
    finally:
        for temp_path in temporary_paths.values():
            temp_path.unlink(missing_ok=True)

    remaining_rejected_files = discover_case_files(dataset_root, rejected_ids)
    if remaining_rejected_files:
        raise RuntimeError(
            f"{len(remaining_rejected_files)} rejected per-case files remain after deletion"
        )
    print("Deletion complete; index tables and per-case files are consistent.")


if __name__ == "__main__":
    main()
