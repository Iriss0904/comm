# Parameter Ranges and Validation Bounds

This document defines all input parameter ranges and output validation bounds used in `batch_run_clinical_v4.m` and the V4 cardiovascular model.

## 1. Input Parameter Ranges (13 Tunable Parameters)

### 1.1 Ventricular Contractility

| Parameter | Range | Unit | Notes |
|---|---|---|---|
| `Elv_max` | 0.5 – 2.5 | mmHg/mL | LV end-systolic elastance (contractility). Estimated from model behavior. |
| `Erv_max` | 0.3 – 2.0 | mmHg/mL | RV end-systolic elastance. Estimated from model behavior. |

### 1.2 Vascular Resistance Scaling

| Parameter | Range | Unit | Notes |
|---|---|---|---|
| `scale_factor` | 0.5 – 1.8 | dimensionless | Multiplicative scaling for systemic vascular resistance (SVR). Clinical SVR range: 700–2500 dyn·s·cm⁻⁵. |
| `Rpulm_scale` | 0.35 – 2.0 | dimensionless | Multiplicative scaling for pulmonary vascular resistance (PVR). Clinical PVR range: 61–350 dyn·s·cm⁻⁵. |

### 1.3 Heart Rate

| Parameter | Range | Unit | Notes |
|---|---|---|---|
| `HR` | 60 – 100 | bpm | Normal resting heart rate. |

### 1.4 Valve Regurgitation Fractions

| Parameter | Range | Unit | Notes |
|---|---|---|---|
| `leak_mi` | 0.00 – 0.10 | fraction | Mitral regurgitation: 0–10%. |
| `leak_ao` | 0.00 – 0.10 | fraction | Aortic regurgitation: 0–10%. |
| `leak_ti` | 0.00 – 0.10 | fraction | Tricuspid regurgitation: 0–10%. |
| `leak_po` | 0.00 – 0.10 | fraction | Pulmonic regurgitation: 0–10%. |

### 1.5 Valve Flow Coefficients

| Parameter | Range | Unit | Notes |
|---|---|---|---|
| `CQmi` | 75 – 350 | model-specific | Mitral valve forward-flow coefficient. Lower values = more stenotic. |
| `CQao` | 60 – 300 | model-specific | Aortic valve forward-flow coefficient. |
| `CQtri` | 80 – 400 | model-specific | Tricuspid valve forward-flow coefficient. |
| `CQpo` | 70 – 350 | model-specific | Pulmonic valve forward-flow coefficient. |

With the global discharge coefficient `Cd = 50`, the effective maximum valve area is `A_max = CQ / Cd`.

## 2. Output Validation Ranges

Simulated outputs outside these ranges are rejected as non-physiological. Ranges marked with (*) are intentionally widened to capture a broader spectrum of virtual patients.

| Metric | Range | Unit | Notes |
|---|---|---|---|
| `SBP` | 50 – 150 | mmHg | Systolic blood pressure |
| `DBP` | 30 – 80 | mmHg | Diastolic blood pressure |
| `MAP` | 30 – 150 | mmHg | Mean arterial pressure |
| `CO` | 1 – 12 | L/min | Cardiac output |
| `EF_lv` | 10 – 80 | % | LV ejection fraction |
| `EF_rv` | 10 – 75 | % | RV ejection fraction |
| `RAP` | -2 – 20 | mmHg | Right atrial pressure |
| `mPAP` | 5 – 60 | mmHg | Mean pulmonary arterial pressure |
| `PCWP` | 0 – 35 | mmHg | Pulmonary capillary wedge pressure |
| `SVR_dyn` | 400 – 3500 (*) | dyn·s·cm⁻⁵ | Systemic vascular resistance. Clinical range: 700–2500. |
| `PVR_dyn` | 30 – 600 (*) | dyn·s·cm⁻⁵ | Pulmonary vascular resistance. Clinical range: 61–350. |
| `SV_lv` | 10 – 200 | mL | Stroke volume |

(*) SVR and PVR validation ranges are wider than the typical clinical range to allow more virtual patients through the filter.

## 3. Unit Conversions

| Quantity | Clinical Unit | Model Unit | Conversion |
|---|---|---|---|
| SVR | dyn·s·cm⁻⁵ | mmHg·s/mL | ÷ 80 |
| PVR | dyn·s·cm⁻⁵ | mmHg·s/mL | ÷ 80 |

Specific ranges:

| Quantity | Clinical (dyn·s·cm⁻⁵) | Model (mmHg·s/mL) |
|---|---|---|
| SVR | 700 – 2500 | 0.525 – 1.88 |
| PVR | 61 – 350 | 0.045 – 0.263 |

Note: 1 mmHg = 1333 dyn/cm².

## 4. Pre-filter Rules (When Enabled)

The pre-filter (currently disabled) rejects implausible parameter *combinations* before simulation. These are soft physiological constraints, not hard clinical cutoffs.

| Rule | Description |
|---|---|
| R1 | Same valve cannot have both severe stenosis AND severe regurgitation |
| R2 | LV/RV contractility ratio must be within 0.15 – 5.0 |
| R3 | Elv_max vs scale_factor coupling |
| R4 | Erv_max vs Rpulm_scale coupling |
| R5 | Severe MR with very low PVR |
| R6 | ≥3 valves simultaneously severely diseased |
| R7 | Very low biventricular contractility + low HR |

## 5. V4 Valve Model Fixed Parameters

| Parameter | Value | Meaning |
|---|---|---|
| `Cd` | 50 | Global discharge coefficient (all valves) |
| `k` | 30 | LSE smoothing sharpness |
| `B_v` | 5 | Generalized logistic steepness |
| `M_v` | 0 | Generalized logistic midpoint offset (mmHg) |
| `nu` | 1 | Generalized logistic asymmetry factor (1 = standard sigmoid) |
