# Windkessel-Based Multivariate Scoring Design

This scoring layer is a post-processing quality-control and cohort-analysis step.
It does not change the cardiovascular DAE simulator.

## Goal

The existing batch pipeline mostly checks whether individual scalar outputs fall
inside broad clinical ranges. That can miss cases where each metric is plausible
alone, but the pressure-flow-compliance-resistance combination is not
physiologically coherent.

This scoring layer adds a Windkessel-informed multivariate check using:

- `C_art_SVPP = SV_lv / PP`
- `Rp_art_MAPflow = MAP / mean(Q_ao)`
- `Zc_art_dPdQ`
- `wk_tau = C_art_SVPP * Rp_art_MAPflow`
- `WK2E_resid_nrmse` as a physics-consistency outlier score

## Categories

- `healthy_like`: normal or near-normal BP and Windkessel metrics.
- `subhealthy_or_mild_pathology`: mild deviation, still plausible.
- `pathologic_possible`: abnormal but physiologically possible patient state.
- `nonphysiologic`: hard-rejected as impossible or extreme simulator artifact.

Only `nonphysiologic` cases are filtered out by default. The scoring is designed
to preserve plausible disease phenotypes.

## Threshold Strategy

The scorer uses three bands:

- `normal`: scores 0.
- `soft`: outside normal but plausible; scores 1 or 2.
- `hard`: outside broad human-plausible bounds; hard rejection.

Initial Windkessel ranges:

| Metric | Normal | Soft plausible | Hard plausible | Units |
|---|---:|---:|---:|---|
| `C_art_SVPP` | 1.0-2.7 | 0.3-4.0 | 0.2-4.5 | mL/mmHg |
| `Rp_art_MAPflow` | 0.6-1.2 | 0.2-3.0 | 0.15-3.5 | mmHg*s/mL |
| `Zc_art_dPdQ` | 0.035-0.08 | 0.005-0.25 | 0.001-0.35 | mmHg*s/mL |
| `wk_tau` | 0.5-2.0 | 0.2-3.0 | 0.1-4.0 | s |

The residual threshold is data-adaptive:

- below cohort q75: normal physics consistency
- q75-q95: borderline
- q95-q99.5: high residual but not automatically impossible
- above q99.5: hard residual outlier, only when at least 100 residual-reference
  cases are available

This avoids pretending that residual has a universal medical cutoff.

## Reference Anchors

- Chemla et al., 1998: `SV/PP` as a total arterial compliance estimate.
  https://pubmed.ncbi.nlm.nih.gov/9486253/
- Aortic impedance and total arterial compliance in-silico ranges.
  https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2021.649866/full
- Merck Manual normal total systemic resistance, used as a clinical resistance
  anchor after unit conversion.
  https://www.merckmanuals.com/professional/multimedia/table/normal-values-for-cardiac-index-and-related-measurements
- AHA BP categories, used to label BP state rather than hard-reject all
  hypertension.
  https://www.heart.org/en/health-topics/high-blood-pressure/understanding-blood-pressure-readings

## Running

After a batch run creates `clinical_batch_results_v4/cases.csv`:

```bash
python generate_data/analysis/score_windkessel_cases.py \
  --dataset-root generate_data/clinical_batch_results_v4
```

For the existing 40k summary dataset in the project root:

```bash
python generate_data/analysis/score_windkessel_cases.py \
  --dataset-root . \
  --cases-csv dataset_40k_cases_labeled.csv \
  --output-dir windkessel_scoring_40k
```

The root-level 40k CSV contains summary metrics only. In that mode the scorer
uses `C_art_SVPP`, `Rp_art_MAPflow`, `wk_tau`, BP, CO, SV, and EF. `Zc` and
Windkessel residual scoring require time-series waveforms and are skipped when
the waveform parquet files are unavailable.

Outputs are written to:

```text
generate_data/clinical_batch_results_v4/windkessel_scoring/
```

Key files:

- `cases_windkessel_scored.csv`
- `cases_windkessel_filtered.csv`
- `windkessel_filter_report.md`
- `windkessel_balance_metrics.csv`
- diagnostic PNGs when matplotlib is installed

## Pre/Post Comparison Logic

The generated report includes an explicit pre/post narrative. The comparison is
not framed as "make every distribution uniform"; that would incorrectly remove
valid disease phenotypes. Instead, the report checks whether:

- `nonphysiologic` cases are removed.
- extreme-bin share decreases for key Windkessel and clinical metrics.
- plausible abnormal cases remain in `subhealthy_or_mild_pathology` or
  `pathologic_possible`.
- bin entropy does not collapse in a way that suggests over-filtering.

This supports the intended story: Windkessel scoring should make the dataset
more physiologically coherent, not artificially healthy.
