# Local data layout

The public repository contains code only.  Keep every dataset outside Git (or
under `data/`, which is ignored).  The Python scripts expect a simulator export
with this shape:

```text
clinical_batch_results/
├── cases.csv
├── timeseries/
│   └── case_XXXX_timeseries.parquet
├── metrics/
│   └── case_XXXX_metrics.parquet
└── metadata/
    └── case_XXXX_metadata.parquet
```

For Windkessel QC, `cases.csv` should include the case ID and the summary
fields used by the scorer (for example `SBP`, `DBP`, `MAP`, `PP`, `CO`,
`SV_lv`, and `EF_lv`).  If waveform diagnostics are not already present, the
scorer reads `time`, `P_sas`, `Q_ao`, and `V_lv` from each time-series parquet
file.

For stages 2 and 3, each case needs:

- `timeseries`: `Q_ao`, `P_sas`, and `P_pas` (plus `time` when building the
  observation cache);
- `metrics`: `HR`, `SBP`, `DBP`, `CO`, `EDV_lv`, `ESV_lv`, `EDV_rv`,
  `ESV_rv`, `sPAP`, `dPAP`, `RAP`, and `PCWP`;
- `cases.csv`: the 13 parameter columns beginning with `param_`.

The M0–M4 definitions are in
[`sbi/configs/multimodal_identifiability_v1.yaml`](../sbi/configs/multimodal_identifiability_v1.yaml).

## Frozen split and cache files

The formal Joint13 NPE uses a fixed train/validation/calibration/test manifest
and a waveform cache.  These files are data artifacts and are not public.
Before running stage 3, make a local copy of
`sbi/configs/joint13_npe_v2.yaml` and set these paths to your local files:

```yaml
cohort:
  manifest: /local/path/to/dataset_manifest.parquet
  cases: /local/path/to/clinical_batch_results/cases.csv
  waveform_cache: /local/path/to/waveforms_3ch_128.npz
artifacts: /local/path/to/joint13_artifacts
registry: /local/path/to/joint13_artifacts/v2_experiment_registry.json
```

Then pass the local config explicitly, for example:

```bash
python -m sbi.analysis.run_joint13_npe \
  --config /local/path/to/joint13_npe_v2.local.yaml \
  --skip-baseline --smoke
```

The final-holdout scripts also require frozen model checkpoints, calibrators,
and a one-time evaluation contract.  They are included for provenance and
reproduction inside an authorized local environment, not as a first command
for a new student.
