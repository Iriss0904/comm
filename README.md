# Summer Twin: simulated heart-failure digital-twin pipeline

This repository contains the **code** for the completed summer research
pipeline.  The goal is to turn simulated cardiovascular observations into a
virtual-patient/digital-twin representation.  It is a research prototype:
it has been evaluated on simulator-generated holdout cases, **not on clinical
patient data**, and it is not a clinical decision tool.

Datasets, waveform files, cached tensors, trained checkpoints, and generated
results are intentionally not in this repository.

## What has been completed

```text
13-parameter prior
        ↓
MATLAB cardiovascular simulator
        ↓
waveforms + clinical summary measurements
        ↓
Windkessel physiology QC
        ↓
three reconstruction experiments
```

| Part | Plain-language question | Main output |
| --- | --- | --- |
| 1. Windkessel QC | Is this simulated case physically / broadly physiologically plausible? | A retained cohort and an audit of rejected cases |
| 2. New virtual-patient data | How do we sample realistic 13-parameter cases and run the simulator reproducibly? | Parameter table plus MATLAB waveform/metric exports |
| 3A. Waveform reconstruction | From noisy aortic flow and a few blood-pressure anchors, can we reconstruct arterial pressure? | Reconstructed `P_sas(t)` waveform |
| 3B. M0–M4 point-prediction screen | Which measurement set helps predict which simulator parameter? | One prediction per target and held-out R² / classification metrics |
| 3C. Joint13 NPE | Given an M0–M4 observation, what complete 13-parameter heart configurations remain possible? | Joint posterior draws: `N × 13` candidate parameter sets |

The separate Agent / active-measurement prototype is deliberately not included
here.

## Repository map

| Folder or file | What to read / run |
| --- | --- |
| `generate_data/sample_parameter_priors.py` and `parameter_priors.yaml` | Samples distribution-aware 13-parameter virtual patients. |
| `generate_data/run_batch_from_table_v4.m` | Reproducible MATLAB batch runner: one parameter-table row becomes one simulated case. |
| `generate_data/src/suit_data_ode_v4.m` | Core cardiovascular simulator. |
| `generate_data/analysis/score_windkessel_cases.py` | Computes Windkessel and broad plausibility diagnostics; writes a QC report. |
| `generate_data/analysis/filter_nonphysiologic_cases.py` | Converts the QC result into a deletion manifest. It is dry-run by default. |
| `generate_data/analysis/build_partial_observation_benchmark.py` | Builds noisy-flow + sparse-BP test scenarios for reconstruction stage 1. |
| `generate_data/analysis/predict_pressure_from_partial_observations.py` | Stage 1: reconstructs `P_sas(t)` using a Windkessel-regularized smoother. |
| `sbi/analysis/screen_multimodal_targets.py` | Stage 2: PCA on waveforms + gradient boosting, separately for each target and M0–M4 scenario. |
| `sbi/data/joint13_tensor_data.py` | Builds the fixed-shape Joint13 input tensors and their masks. |
| `sbi/models/multimodal_encoder.py` | CNN/scalar encoder that converts observed fields and masks into one context vector. |
| `sbi/models/mixed_joint_npe.py` | Stage 3: 9-dimensional flow plus four zero-inflated leak heads; samples complete 13D candidates. |
| `sbi/analysis/run_joint13_npe.py` | Trains the Joint13 NPE. |
| `sbi/analysis/calibrate_joint13_npe_v2.py` and `evaluate_joint13_v2_final_holdout.py` | Calibration and sealed simulator-holdout evaluation code. |

## The five measurement scenarios

The same names are used by stages 2 and 3.  M1 is deliberately a bedside-only
scenario; M2–M4 add information cumulatively.

| Scenario | Available input |
| --- | --- |
| M0 | `Q_ao(t)` and `P_sas(t)` waveforms |
| M1 | Bedside scalars: HR, SBP, DBP, CO |
| M2 | M0 + M1 |
| M3 | M2 + echo volumes: LV/RV EDV and ESV |
| M4 | M3 + right-heart catheterization: sPAP, dPAP, RAP, PCWP |

In M1–M4, HR is an observed input rather than a latent parameter that the
model has recovered.  Also, SBP/DBP and `P_sas(t)` both come from the same
simulated arterial-pressure signal, so their combined simulated benefit must
not be interpreted as independent clinical information gain.

## How the three reconstruction stages differ

| Stage | Input | Method | Output | Why it exists |
| --- | --- | --- | --- | --- |
| 1 | Noisy `Q_ao(t)` + sparse BP anchor points | Windkessel-regularized pressure smoother | One reconstructed `P_sas(t)` | Tests whether a missing waveform can be recovered from partial monitoring. It does **not** infer 13 parameters. |
| 2 | One of M0–M4 | Waveform PCA + HistGradientBoosting | One value per target; held-out R² for continuous targets | Fast, interpretable screen of target–measurement identifiability. Each target/scenario is fit separately; this is not a joint heart model. |
| 3 | One of M0–M4, represented with field masks | Mask-conditioned CNN/scalar encoder + normalizing flow + leak hurdle heads | `N` complete 13D draws, not one mandatory answer | Represents non-identifiability: several parameter combinations can explain the same observation. Each row can be replayed in MATLAB as one candidate digital twin. |

The Joint13 target order is:

```text
Elv_max, Erv_max, scale_factor, Rpulm_scale, CQmi, CQao, CQtri, CQpo, HR,
leak_mi, leak_ao, leak_ti, leak_po
```

## Quick start: inspect the code

Python 3.10 or 3.11 is recommended.  MATLAB is additionally required for the
forward simulator.

```bash
git clone https://github.com/Iriss0904/comm.git
cd comm
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pytest -q tests/sbi/test_mixed_joint_npe.py tests/sbi/test_multimodal_observation_builder.py
```

These tests use synthetic arrays/files only; no project dataset is needed.

## First runs with a local dataset

Read [docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md) before running any data-facing
command.  It lists the expected local files and reminds you which paths in the
YAML contracts must be changed for your own dataset location.

Examples:

```bash
# QC: creates CSV/Markdown/figure outputs; does not alter the dataset.
python generate_data/analysis/score_windkessel_cases.py \
  --dataset-root /path/to/clinical_batch_results

# Create a partial-observation benchmark for stage 1.
python generate_data/analysis/build_partial_observation_benchmark.py \
  --dataset-root /path/to/clinical_batch_results \
  --output-root outputs/partial_observation_benchmark

# Stage 1: reconstruct arterial pressure.
python generate_data/analysis/predict_pressure_from_partial_observations.py \
  --benchmark-root outputs/partial_observation_benchmark

# Stage 2: PCA + gradient boosting M0–M4 screen.
python -m sbi.analysis.screen_multimodal_targets \
  --root /path/to/clinical_batch_results \
  --manifest /path/to/frozen_manifest.parquet \
  --output outputs/multimodal_screen \
  --waveform-cache outputs/waveforms_3ch_128.npz
```

`filter_nonphysiologic_cases.py` is the only script above that can delete
dataset files.  Run it without `--execute` first, inspect its audit folder,
and use `--execute` only after manual confirmation.

## What is intentionally absent

- No virtual-patient datasets, waveform files, or per-case metadata.
- No NPE checkpoints, cached tensors, final-holdout files, or generated plots.
- No patient data and no Agent / UI code.

This keeps the public repository light and makes the separation between code,
data, and trained artifacts explicit.
