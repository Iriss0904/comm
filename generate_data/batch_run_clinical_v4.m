% =========================================================================
% batch_run_clinical_v4.m
% Batch Virtual Patient Generation using V4 Valve Model (LSE + Gen. Logistic)
% =========================================================================
%
% Overview:
%   Generates a population of virtual patients from 13 cardiovascular input
%   parameters. In the default from_table mode, the parameter table is produced
%   by inverse-CDF LHS priors, then each row is simulated with suit_data_ode_v4.
%   Output validation is optional and disabled by default, so every
%   solver-successful case is exported.
%
% Pipeline:
%   Prior/Table Sampling --> Optional Pre-filter --> Simulation
%                                              --> Optional Output Validation
%                                              --> Export solver-successful cases
%
% Outputs:
%   timeseries/               - Individual Parquet waveform files for each exported case
%   metrics/                  - Individual Parquet metrics files for each exported case
%   metadata/                 - Individual Parquet metadata files for each exported case
%   sim_runs_catalog.parquet  - Master catalog of exported cases
%   cases.csv                 - Summary table of exported cases
%   all_summaries.mat         - Full workspace snapshot for debugging
%   sweep_log.txt             - Run log
%   clinical_batch_v4_overview.png - Visualization (if >= 5 exported cases)
%
% Parameter and validation range sources are documented in:
%   parameter_references.md  (in repository root)
% That file contains full clinical ranges, units, and literature citations.
% =========================================================================

clc; clear; close all;

% Ensure shared dependency functions remain discoverable after folder cleanup.
script_dir = fileparts(mfilename('fullpath'));

src_dir = fullfile(script_dir, 'src');
dep_dir = fullfile(script_dir, 'dependencies');

if exist(src_dir, 'dir')
    addpath(genpath(src_dir));
elseif exist(dep_dir, 'dir')
    addpath(genpath(dep_dir));
else
    error(['Could not find the helper-function folder. Expected either ', ...
           '"src/" or "dependencies/" in the repository root.']);
end

%% ==================== USER CONFIGURATION ====================
% Modify this section to customize sampling, simulation, and output.

% --- Sampling Mode ---
% Set sampling_mode to control how parameter combinations are generated:
%   'lhs'        - Latin Hypercube Sampling, uniformly mapped to [min, max].
%                  Good for design-space coverage, NOT a realistic population.
%   'from_table' - Read a pre-generated parameter table (CSV) and simulate it
%                  row by row. Use this with the prior-aware, distribution-aware
%                  table produced by sample_parameter_priors.py (inverse-CDF LHS).
%                  This is the realistic-population mode. (default)
%   'step_sweep' - Deterministic grid sweep on a SUBSET of parameters;
%                  remaining parameters are held at their fixed default values.
%                  Configure sweep_params below.
sampling_mode = 'from_table';

% --- Input Table (for 'from_table' mode) ---
% CSV with one column per parameter, names matching param_defs below. Extra
% columns (e.g. scenario_id) are ignored. HR is rounded to the nearest integer.
input_param_table_path = fullfile(fileparts(mfilename('fullpath')), ...
    'prior_outputs', 'parameter_table_prior_40000_seed42.csv');

% --- Sampling (for 'lhs' mode) ---
n_cases   = 10;          % Number of LHS samples (total virtual patients to attempt)
rng_seed  = 42;          % Random seed for reproducibility (set [] to disable)

% --- Step Sweep Configuration (for 'step_sweep' mode) ---
% Each row: {'param_name', min, max, n_steps}
% Only the listed parameters are swept; all others stay at their defaults
% defined in param_defs below. Total cases = product of all n_steps.
sweep_params = { ...
    'Elv_max',      0.5,   2.5,   5;   ...
    'scale_factor', 0.5,   1.8,   4;   ...
};
% Default values for non-swept parameters (used in step_sweep mode)
sweep_defaults = struct( ...
    'Elv_max', 1.40, 'Erv_max', 1.10, 'scale_factor', 1.00, ...
    'Rpulm_scale', 1.00, 'HR', 75, ...
    'leak_mi', 0.02, 'leak_ao', 0.01, 'leak_ti', 0.02, 'leak_po', 0.01, ...
    'CQmi', 250, 'CQao', 220, 'CQtri', 280, 'CQpo', 240);

% --- Dataset Expansion Mode ---
% Set expand_existing = true to load an existing dataset and only generate
% NEW cases that do not duplicate parameter combinations already present.
% Requires existing_csv_path to point to the previous cases.csv.
expand_existing    = false;
existing_csv_path  = '';   % e.g. fullfile(output_dir, 'cases.csv')
duplicate_tol      = 1e-6; % tolerance for detecting duplicate parameter rows

% --- Simulation ---
t_total   = 15;          % Simulation duration per case (seconds), must be >= 15 for 10-15 s export
n_points  = 15000;       % Number of time points per simulation

% --- Output Validation ---
% Set false to export every solver-successful case. This preserves the
% distribution-aware input priors in the generated dataset, except for any
% solver failures.
enable_output_validation = false;

% --- Output Directory ---
output_dir = fullfile(fileparts(mfilename('fullpath')), 'clinical_batch_results_v4');

% --- 13 Tunable Parameters: Clinical Ranges [min, max] ---
% Each row: {'name', min_value, max_value}
% These define the parameter space for virtual patient generation.
%   - Elv_max:      LV contractility (0.5=severe HF, 2.5=hyperdynamic)
%   - Erv_max:      RV contractility
%   - scale_factor: Systemic vascular resistance scaling
%   - Rpulm_scale:  Pulmonary vascular resistance scaling
%   - HR:           Heart rate (bpm)
%   - leak_*:       Valve regurgitation fraction (0=none, 0.10=severe)
%   - CQ*:          Valve flow coefficient (low=stenosis, high=normal)
param_defs = { ...
    'Elv_max',      0.5,   2.5;   ...
    'Erv_max',      0.3,   2.0;   ...
    'scale_factor', 0.5,   1.8;   ...
    'Rpulm_scale',  0.35,  2.0;   ...
    'HR',           60,    100;   ...
    'leak_mi',      0,     0.10;  ...
    'leak_ao',      0,     0.10;  ...
    'leak_ti',      0,     0.10;  ...
    'leak_po',      0,     0.10;  ...
    'CQmi',         75,    350;   ...
    'CQao',         60,    300;   ...
    'CQtri',        80,    400;   ...
    'CQpo',         70,    350;   ...
};

% --- Output Validation Ranges ---
% Simulated outputs outside these ranges are rejected as non-physiological.
% Adjust these to broaden or tighten the acceptance criteria.
valid_ranges = struct( ...
    'SBP',      [50,  150], ...   % Systolic blood pressure (mmHg)
    'DBP',      [30,  80],  ...   % Diastolic blood pressure (mmHg)
    'MAP',      [30,  150], ...   % Mean arterial pressure (mmHg)
    'CO',       [1,   12],  ...   % Cardiac output (L/min)
    'EF_lv',    [10,  80],  ...   % LV ejection fraction (%)
    'EF_rv',    [10,  75],  ...   % RV ejection fraction (%)
    'RAP',      [-2,  20],  ...   % Right atrial pressure (mmHg)
    'mPAP',     [5,   60],  ...   % Mean pulmonary arterial pressure (mmHg)
    'PCWP',     [0,   35],  ...   % Pulmonary capillary wedge pressure (mmHg)
    'SVR_dyn',  [400, 3500],...   % Systemic vascular resistance (dyn*s*cm^-5)
    'PVR_dyn',  [30,  600], ...   % Pulmonary vascular resistance (dyn*s*cm^-5)
    'SV_lv',    [10,  200]  ...   % Stroke volume (mL)
);

% --- Pre-filter Threshold ---
% Leak values above this are considered "severe regurgitation" for
% the physiological plausibility pre-filter rules below.
LEAK_SEVERE = 0.07;

%% ==================== INITIALIZATION ====================

param_names = param_defs(:, 1);
param_min   = cell2mat(param_defs(:, 2));
param_max   = cell2mat(param_defs(:, 3));
n_params    = numel(param_names);

if ~exist(output_dir, 'dir'), mkdir(output_dir); end

ts_dir = fullfile(output_dir, 'timeseries');
mt_dir = fullfile(output_dir, 'metrics');
md_dir = fullfile(output_dir, 'metadata');

if ~exist(ts_dir, 'dir'), mkdir(ts_dir); end
if ~exist(mt_dir, 'dir'), mkdir(mt_dir); end
if ~exist(md_dir, 'dir'), mkdir(md_dir); end

log_file = fullfile(output_dir, 'sweep_log.txt');
fid_log  = fopen(log_file, 'w');

%% ==================== PARAMETER SAMPLING ====================

if strcmp(sampling_mode, 'lhs')
    % --- Latin Hypercube Sampling ---
    if ~isempty(rng_seed)
        rng(rng_seed);
    end
    lhs_unit = simple_lhs(n_cases, n_params);
    param_table = bsxfun(@plus, param_min', ...
        bsxfun(@times, lhs_unit, (param_max - param_min)'));

    idx_HR = find(strcmp(param_names, 'HR'));
    param_table(:, idx_HR) = round(param_table(:, idx_HR));

    fprintf('Sampling mode: LHS (%d cases)\n', n_cases);
    fprintf(fid_log, 'Sampling mode: LHS (%d cases)\n', n_cases);

elseif strcmp(sampling_mode, 'from_table')
    % --- Pre-generated Parameter Table (prior-aware sampling) ---
    if ~exist(input_param_table_path, 'file')
        error('from_table mode: input table not found: %s', input_param_table_path);
    end
    T_params = readtable(input_param_table_path);
    missing_cols = param_names(~ismember(param_names, T_params.Properties.VariableNames));
    if ~isempty(missing_cols)
        error('from_table mode: CSV missing parameter columns: %s', strjoin(missing_cols, ', '));
    end

    n_cases = height(T_params);
    param_table = zeros(n_cases, n_params);
    for p = 1:n_params
        param_table(:, p) = T_params.(param_names{p});
    end

    idx_HR = find(strcmp(param_names, 'HR'));
    param_table(:, idx_HR) = round(param_table(:, idx_HR));

    fprintf('Sampling mode: from_table (%d cases from %s)\n', n_cases, input_param_table_path);
    fprintf(fid_log, 'Sampling mode: from_table (%d cases from %s)\n', n_cases, input_param_table_path);

elseif strcmp(sampling_mode, 'step_sweep')
    % --- Deterministic Step Sweep ---
    n_sweep_params = size(sweep_params, 1);
    sweep_grids = cell(n_sweep_params, 1);
    for s = 1:n_sweep_params
        sweep_grids{s} = linspace(sweep_params{s,2}, sweep_params{s,3}, sweep_params{s,4});
    end

    grid_args = cell(1, n_sweep_params);
    [grid_args{:}] = ndgrid(sweep_grids{:});
    n_cases = numel(grid_args{1});

    param_table = zeros(n_cases, n_params);
    for p = 1:n_params
        pn = param_names{p};
        if isfield(sweep_defaults, pn)
            param_table(:, p) = sweep_defaults.(pn);
        else
            param_table(:, p) = (param_min(p) + param_max(p)) / 2;
        end
    end

    for s = 1:n_sweep_params
        col_idx = find(strcmp(param_names, sweep_params{s,1}));
        param_table(:, col_idx) = grid_args{s}(:);
    end

    idx_HR = find(strcmp(param_names, 'HR'));
    param_table(:, idx_HR) = round(param_table(:, idx_HR));

    fprintf('Sampling mode: step_sweep (%d cases from %d swept parameters)\n', n_cases, n_sweep_params);
    fprintf(fid_log, 'Sampling mode: step_sweep (%d cases)\n', n_cases);
    for s = 1:n_sweep_params
        fprintf('  %s: %d steps in [%.3f, %.3f]\n', sweep_params{s,1}, sweep_params{s,4}, sweep_params{s,2}, sweep_params{s,3});
    end

else
    error('Unknown sampling_mode: %s. Use ''lhs'', ''from_table'', or ''step_sweep''.', sampling_mode);
end

% --- Dataset Expansion: Remove Duplicate Rows ---
if expand_existing && ~isempty(existing_csv_path) && exist(existing_csv_path, 'file')
    T_existing = readtable(existing_csv_path);
    param_col_names = strcat('param_', param_names);
    existing_params = zeros(height(T_existing), n_params);
    for p = 1:n_params
        if ismember(param_col_names{p}, T_existing.Properties.VariableNames)
            existing_params(:, p) = T_existing.(param_col_names{p});
        end
    end

    is_duplicate = false(n_cases, 1);
    for i = 1:n_cases
        diffs = abs(existing_params - param_table(i, :));
        max_diff_per_row = max(diffs, [], 2);
        if any(max_diff_per_row < duplicate_tol)
            is_duplicate(i) = true;
        end
    end
    n_removed = sum(is_duplicate);
    param_table = param_table(~is_duplicate, :);
    n_cases = size(param_table, 1);
    fprintf('Dataset expansion: removed %d duplicate rows, %d new cases remain\n', n_removed, n_cases);
    fprintf(fid_log, 'Expansion: removed %d duplicates, %d new cases\n', n_removed, n_cases);
end

% Save parameter table for reproducibility / recovery
param_table_tbl = array2table(param_table, 'VariableNames', param_names);
param_table_path = fullfile(output_dir, 'param_table_50k.mat');

param_table_backup = param_table;
param_table = param_table_tbl;
save(param_table_path, 'param_table', 'param_defs', 'n_cases');
param_table = param_table_backup;

fprintf('Parameter table saved: %s\n', param_table_path);
fprintf(fid_log, 'Parameter table: %s\n', param_table_path);

%% ==================== PHYSIOLOGICAL PRE-FILTER (DISABLED) ====================
% Pre-filter is currently DISABLED per advisor request. All LHS samples
% will be simulated. To re-enable, uncomment the rule block below.
%
% When enabled, this section removes implausible parameter COMBINATIONS
% before simulation to avoid wasting compute. These are soft constraints
% based on cardiovascular physiology; final quality control is done by
% output validation.

idx = struct();
for k = 1:n_params
    idx.(param_names{k}) = k;
end

keep_mask = true(n_cases, 1);
n_prefiltered = 0;

% --- PRE-FILTER RULES (COMMENTED OUT) ---
% Uncomment the block below to re-enable physiological pre-filtering.
%{
reject_rule = zeros(n_cases, 1);

for i = 1:n_cases
    Elv = param_table(i, idx.Elv_max);
    Erv = param_table(i, idx.Erv_max);
    sf  = param_table(i, idx.scale_factor);
    rps = param_table(i, idx.Rpulm_scale);
    hr  = param_table(i, idx.HR);
    l_mi = param_table(i, idx.leak_mi);
    l_ao = param_table(i, idx.leak_ao);
    l_ti = param_table(i, idx.leak_ti);
    l_po = param_table(i, idx.leak_po);
    cq_mi = param_table(i, idx.CQmi);
    cq_ao = param_table(i, idx.CQao);
    cq_ti = param_table(i, idx.CQtri);
    cq_po = param_table(i, idx.CQpo);

    % Rule 1: Same valve should not have both severe stenosis AND severe regurgitation
    if (cq_mi < 105 && l_mi > LEAK_SEVERE) || ...
       (cq_ao < 90  && l_ao > LEAK_SEVERE) || ...
       (cq_ti < 120 && l_ti > LEAK_SEVERE) || ...
       (cq_po < 105 && l_po > LEAK_SEVERE)
        keep_mask(i) = false; reject_rule(i) = 1; continue;
    end

    % Rule 2: LV/RV contractility ratio should not be extreme
    ratio_LR = Elv / max(Erv, 0.01);
    if ratio_LR > 5 || ratio_LR < 0.15
        keep_mask(i) = false; reject_rule(i) = 2; continue;
    end

    % Rule 3: Elv_max vs scale_factor coupling
    if (Elv < 0.8 && sf < 0.6)
        keep_mask(i) = false; reject_rule(i) = 3; continue;
    end
    if (Elv > 2.0 && sf > 1.6)
        keep_mask(i) = false; reject_rule(i) = 3; continue;
    end

    % Rule 4: Erv_max vs Rpulm_scale coupling
    if (rps > 1.5 && Erv > 1.8)
        keep_mask(i) = false; reject_rule(i) = 4; continue;
    end
    if (Erv < 0.5 && rps < 0.5)
        keep_mask(i) = false; reject_rule(i) = 4; continue;
    end

    % Rule 5: Severe MR -> pulmonary congestion -> PVR should not be very low
    if (l_mi > LEAK_SEVERE && rps < 0.5)
        keep_mask(i) = false; reject_rule(i) = 5; continue;
    end

    % Rule 6: Multiple valves simultaneously severely diseased is rare
    n_severe_regurg = (l_mi > LEAK_SEVERE) + (l_ao > LEAK_SEVERE) + ...
                      (l_ti > LEAK_SEVERE) + (l_po > LEAK_SEVERE);
    if n_severe_regurg >= 3
        keep_mask(i) = false; reject_rule(i) = 6; continue;
    end
    n_severe_stenosis = (cq_mi < 140) + (cq_ao < 120) + ...
                        (cq_ti < 160) + (cq_po < 140);
    if n_severe_stenosis >= 3
        keep_mask(i) = false; reject_rule(i) = 6; continue;
    end

    % Rule 7: Very low biventricular contractility + low HR -> near cardiac arrest
    if (Elv < 0.7 && Erv < 0.5 && hr < 65)
        keep_mask(i) = false; reject_rule(i) = 7; continue;
    end
end

n_prefiltered = sum(~keep_mask);
rule_names = {'Stenosis+Regurg same valve', 'LV/RV ratio extreme', ...
              'Elv vs SVR mismatch', 'Erv vs PVR mismatch', ...
              'MR vs PVR mismatch', 'Multi-valve severe disease', ...
              'Low contractility+low HR'};
fprintf('Pre-filter rejection summary:\n');
for r = 1:7
    cnt = sum(reject_rule == r);
    if cnt > 0
        fprintf('  Rule %d (%s): %d cases\n', r, rule_names{r}, cnt);
    end
end
fprintf('  Total rejected: %d / %d (%.1f%%)\n\n', n_prefiltered, n_cases, 100*n_prefiltered/n_cases);
%}

fprintf('Pre-filter: DISABLED (all %d samples will be simulated)\n\n', n_cases);

param_table_filtered = param_table(keep_mask, :);
n_run = size(param_table_filtered, 1);

%% ==================== PRINT RUN INFO ====================

fprintf('=========================================================\n');
fprintf(' batch_run_clinical_v4: V4 Valve Model Batch Simulation\n');
fprintf('=========================================================\n');
fprintf(' Input samples: %d, Parameters: %d\n', n_cases, n_params);
fprintf(' Pre-filtered: %d (%.1f%%)\n', n_prefiltered, 100*n_prefiltered/n_cases);
fprintf(' Cases to run: %d\n', n_run);
if enable_output_validation
    fprintf(' Output validation: ENABLED\n');
else
    fprintf(' Output validation: DISABLED (export every solver-successful case)\n');
end
fprintf('---------------------------------------------------------\n');
fprintf(' Parameter ranges:\n');
for k = 1:n_params
    fprintf('   %-15s [%7.3f, %7.3f]\n', param_names{k}, param_min(k), param_max(k));
end
fprintf('---------------------------------------------------------\n');
vf = fieldnames(valid_ranges);
if enable_output_validation
    fprintf(' Output validation ranges (%d metrics):\n', numel(vf));
else
    fprintf(' Output validation ranges (%d metrics, inactive):\n', numel(vf));
end
for k = 1:numel(vf)
    r = valid_ranges.(vf{k});
    fprintf('   %-10s [%7.1f, %7.1f]\n', vf{k}, r(1), r(2));
end
fprintf('=========================================================\n\n');

fprintf(fid_log, 'batch_run_clinical_v4 log\n');
fprintf(fid_log, 'Date: %s\n', datestr(now));
fprintf(fid_log, 'n_cases: %d, n_prefiltered: %d, n_run: %d\n', ...
    n_cases, n_prefiltered, n_run);
if strcmp(sampling_mode, 'lhs') && ~isempty(rng_seed)
    fprintf(fid_log, 'rng_seed: %d\n', rng_seed);
else
    fprintf(fid_log, 'sampling_mode: %s\n', sampling_mode);
end
if enable_output_validation
    fprintf(fid_log, 'output_validation: enabled\n\n');
else
    fprintf(fid_log, 'output_validation: disabled\n\n');
end

%% ==================== MAIN SIMULATION LOOP ====================

all_summaries  = cell(n_run, 1);
success_flag   = false(n_run, 1);
valid_flag     = false(n_run, 1);
reject_reasons = cell(n_run, 1);
solve_times    = zeros(n_run, 1);
catalog_rows   = cell(n_run, 1);

timer_total = tic;

for k = 1:n_run
    row = param_table_filtered(k, :);
    case_id = sprintf('case_%04d', k);

    try
        [summary_k, raw_k] = suit_data_ode_v4( ...
            row(idx.Elv_max), row(idx.scale_factor), ...
            'HR',           row(idx.HR), ...
            'Erv_max',      row(idx.Erv_max), ...
            'Rpulm_scale',  row(idx.Rpulm_scale), ...
            'leak_mi',      row(idx.leak_mi), ...
            'leak_ao',      row(idx.leak_ao), ...
            'leak_ti',      row(idx.leak_ti), ...
            'leak_po',      row(idx.leak_po), ...
            'CQmi',         row(idx.CQmi), ...
            'CQao',         row(idx.CQao), ...
            'CQtri',        row(idx.CQtri), ...
            'CQpo',         row(idx.CQpo), ...
            't_total', t_total, 'n_points', n_points, ...
            'n_last_cycles', 3, 'verbose', false);

        success_flag(k) = true;
        solve_times(k)  = raw_k.solve_time;

        % Output validation. When disabled, every solver-successful case is
        % exported so the accepted dataset follows the input prior table.
        if enable_output_validation
            [is_valid, reasons] = validate_clinical_output(summary_k, valid_ranges);
        else
            is_valid = true;
            reasons = {};
        end
        valid_flag(k) = is_valid;
        reject_reasons{k} = reasons;

        % Save exported cases -> Parquet dataset format. With output
        % validation disabled, this means every solver-successful case.
        if is_valid
            catalog_rows{k} = export_one_case_to_parquet(case_id, raw_k, summary_k, output_dir);
        end

        summary_k.case_id = k;
        all_summaries{k}  = summary_k;

        status_char = '?';
        if is_valid, status_char = 'OK'; else, status_char = 'REJECT'; end
        fprintf('[%s] %s  Elv=%.2f Erv=%.2f sf=%.2f rps=%.2f HR=%d  SBP=%.0f CO=%.2f EF=%.1f%%', ...
            case_id, status_char, ...
            row(idx.Elv_max), row(idx.Erv_max), ...
            row(idx.scale_factor), row(idx.Rpulm_scale), ...
            row(idx.HR), summary_k.SBP, summary_k.CO, summary_k.EF_lv);
        if ~is_valid && ~isempty(reasons)
            fprintf('  [%s]', strjoin(reasons, '; '));
        end
        fprintf('  (%.1fs)\n', raw_k.solve_time);

        fprintf(fid_log, '[%s] %s  Elv=%.2f Erv=%.2f sf=%.2f rps=%.2f HR=%d  SBP=%.0f CO=%.2f EF=%.1f%%', ...
            case_id, status_char, ...
            row(idx.Elv_max), row(idx.Erv_max), ...
            row(idx.scale_factor), row(idx.Rpulm_scale), ...
            row(idx.HR), summary_k.SBP, summary_k.CO, summary_k.EF_lv);
        if ~is_valid && ~isempty(reasons)
            fprintf(fid_log, '  [%s]', strjoin(reasons, '; '));
        end
        fprintf(fid_log, '  (%.1fs)\n', raw_k.solve_time);

    catch ME
        fprintf('[%s] FAIL: %s\n', case_id, ME.message);
        fprintf(fid_log, '[%s] FAIL: %s\n', case_id, ME.message);
        success_flag(k) = false;
        valid_flag(k)   = false;
    end
end

total_time = toc(timer_total);

%% ==================== SUMMARY REPORT ====================

n_success = sum(success_flag);
n_valid   = sum(valid_flag);
n_fail    = sum(~success_flag);
n_reject  = n_success - n_valid;

fprintf('\n=========================================================\n');
fprintf('                  Simulation Summary\n');
fprintf('=========================================================\n');
fprintf(' Input samples:    %d\n', n_cases);
fprintf(' Pre-filtered:     %d (%.1f%%)\n', n_prefiltered, 100*n_prefiltered/n_cases);
fprintf(' Cases run:        %d\n', n_run);
fprintf(' Solver success:   %d (%.1f%%)\n', n_success, 100*n_success/n_run);
fprintf(' Solver failure:   %d (%.1f%%)\n', n_fail, 100*n_fail/n_run);
if enable_output_validation
    fprintf(' Validation pass:  %d (%.1f%% of success)\n', n_valid, 100*n_valid/max(n_success,1));
    fprintf(' Validation reject:%d (%.1f%% of success)\n', n_reject, 100*n_reject/max(n_success,1));
    fprintf(' Final valid data: %d\n', n_valid);
else
    fprintf(' Output validation: DISABLED\n');
    fprintf(' Exported data:    %d solver-successful cases\n', n_valid);
end
fprintf(' Total time:       %.1f s (avg %.2f s/case)\n', total_time, total_time/n_run);
fprintf('=========================================================\n\n');

% Rejection reason breakdown
if n_reject > 0
    all_reasons = {};
    for k = 1:n_run
        if success_flag(k) && ~valid_flag(k) && ~isempty(reject_reasons{k})
            all_reasons = [all_reasons, reject_reasons{k}]; %#ok<AGROW>
        end
    end
    if ~isempty(all_reasons)
        reason_fields = cellfun(@(s) regexp(s, '^(\w+)=', 'tokens', 'once'), all_reasons, 'UniformOutput', false);
        reason_fields = [reason_fields{:}];
        [unique_fields, ~, ic] = unique(reason_fields);
        counts = accumarray(ic, 1);
        [counts, sort_idx] = sort(counts, 'descend');
        unique_fields = unique_fields(sort_idx);
        fprintf(' Rejection reason breakdown (top reasons):\n');
        for r = 1:numel(unique_fields)
            fprintf('   %-12s: %d times (%.1f%%)\n', unique_fields{r}, counts(r), 100*counts(r)/n_reject);
        end
        fprintf('\n');
    end
end

fprintf(fid_log, '\n--- Summary ---\n');
if enable_output_validation
    fprintf(fid_log, 'Success: %d/%d, Valid: %d, Rejected: %d, Failed: %d\n', ...
        n_success, n_run, n_valid, n_reject, n_fail);
else
    fprintf(fid_log, 'Success: %d/%d, Exported: %d, Failed: %d, Output validation disabled\n', ...
        n_success, n_run, n_valid, n_fail);
end
fprintf(fid_log, 'Total time: %.1f s\n', total_time);

%% ==================== VALID DATA QUALITY STATISTICS ====================

if n_valid > 0
    idx_valid = find(valid_flag);
    fprintf(' Valid data quality statistics (%d samples):\n', n_valid);
    fprintf(' %-12s %10s %10s %10s %10s\n', 'Metric', 'Mean', 'Std', 'Min', 'Max');
    fprintf(' %s\n', repmat('-', 1, 55));

    key_metrics = {'SBP','DBP','MAP','CO','EF_lv','EF_rv','SV_lv','mPAP','PCWP','RAP','SVR_dyn','PVR_dyn', ...
        'C_art_SVPP','Rp_art_MAPflow','WK2E_resid_nrmse','WK3E_resid_nrmse'};
    for m = 1:numel(key_metrics)
        fn = key_metrics{m};
        if ~isfield(all_summaries{idx_valid(1)}, fn)
            continue;
        end
        vals = zeros(n_valid, 1);
        for j = 1:n_valid
            vals(j) = all_summaries{idx_valid(j)}.(fn);
        end
        vals_finite = vals(isfinite(vals));
        if isempty(vals_finite)
            fprintf(' %-12s %10.2f %10.2f %10.2f %10.2f\n', fn, NaN, NaN, NaN, NaN);
        else
            fprintf(' %-12s %10.2f %10.2f %10.2f %10.2f\n', fn, ...
                mean(vals_finite), std(vals_finite), min(vals_finite), max(vals_finite));
        end
    end
    fprintf('\n');
end

%% ==================== WRITE PARQUET CATALOG ====================

idx_valid_catalog = find(valid_flag);

if ~isempty(idx_valid_catalog)
    Tcat = vertcat(catalog_rows{idx_valid_catalog});
    catalog_path = fullfile(output_dir, 'sim_runs_catalog.parquet');
    parquetwrite(catalog_path, Tcat);
    fprintf('Parquet catalog saved: %s (%d rows)\n', catalog_path, height(Tcat));
    fprintf(fid_log, 'Parquet catalog: %s (%d rows)\n', catalog_path, height(Tcat));
else
    if enable_output_validation
        warning('No valid cases -- sim_runs_catalog.parquet not written.');
        fprintf(fid_log, 'No valid cases -- sim_runs_catalog.parquet not written.\n');
    else
        warning('No solver-successful cases -- sim_runs_catalog.parquet not written.');
        fprintf(fid_log, 'No solver-successful cases -- sim_runs_catalog.parquet not written.\n');
    end
end

%% ==================== EXPORT CSV ====================

idx_valid_csv = find(valid_flag);
if isempty(idx_valid_csv)
    if enable_output_validation
        warning('No valid cases passed output validation!');
    else
        warning('No solver-successful cases to export!');
    end
    fclose(fid_log);
    return;
end

field_names_csv = fieldnames(all_summaries{idx_valid_csv(1)});
n_valid_csv = numel(idx_valid_csv);
T = table();

for f = 1:numel(field_names_csv)
    fn = field_names_csv{f};
    col = zeros(n_valid_csv, 1);
    for j = 1:n_valid_csv
        val = all_summaries{idx_valid_csv(j)}.(fn);
        if isnumeric(val) && isscalar(val)
            col(j) = val;
        else
            col(j) = NaN;
        end
    end
    T.(fn) = col;
end

csv_path = fullfile(output_dir, 'cases.csv');
writetable(T, csv_path);
fprintf('CSV saved: %s (%d rows x %d cols)\n', csv_path, height(T), width(T));

mat_summary_path = fullfile(output_dir, 'all_summaries.mat');
save(mat_summary_path, 'T', 'all_summaries', 'success_flag', 'valid_flag', ...
    'reject_reasons', 'param_defs', 'param_table', 'param_table_filtered', ...
    'valid_ranges', 'enable_output_validation', 'n_cases', 'sampling_mode', ...
    't_total', 'n_points');
fprintf('MAT summary saved: %s\n', mat_summary_path);

fprintf(fid_log, 'CSV: %s (%d rows)\n', csv_path, height(T));
fclose(fid_log);

%% ==================== VISUALIZATION ====================

if n_valid >= 5
    figure('Position', [50 50 1600 800], 'Name', 'Clinical Batch V4 Overview');

    subplot(2,3,1);
    scatter(T.CO, T.SBP, 20, T.EF_lv, 'filled', 'MarkerFaceAlpha', 0.6);
    colorbar; xlabel('CO (L/min)'); ylabel('SBP (mmHg)');
    title('SBP vs CO (color=EF_{LV})'); grid on;

    subplot(2,3,2);
    histogram(T.EF_lv, 20, 'FaceColor', [0.3 0.6 0.9]);
    xlabel('EF_{LV} (%)'); ylabel('Count');
    title('LV Ejection Fraction Distribution'); grid on;

    subplot(2,3,3);
    scatter(T.SVR_dyn, T.PVR_dyn, 20, T.CO, 'filled', 'MarkerFaceAlpha', 0.6);
    colorbar; xlabel('SVR (dyn*s*cm^{-5})'); ylabel('PVR (dyn*s*cm^{-5})');
    title('SVR vs PVR (color=CO)'); grid on;

    subplot(2,3,4);
    scatter(T.PCWP, T.mPAP, 20, T.EF_rv, 'filled', 'MarkerFaceAlpha', 0.6);
    colorbar; xlabel('PCWP (mmHg)'); ylabel('mPAP (mmHg)');
    title('mPAP vs PCWP (color=EF_{RV})'); grid on;

    subplot(2,3,5);
    scatter(T.param_Elv_max, T.param_scale_factor, 20, T.CO, 'filled', 'MarkerFaceAlpha', 0.6);
    colorbar; xlabel('Elv_{max}'); ylabel('scale\_factor');
    title('Input Coverage (color=CO)'); grid on;

    subplot(2,3,6);
    pie_data = [n_valid, n_reject, n_fail, n_prefiltered];
    pie_labels = {sprintf('Valid (%d)', n_valid), ...
                  sprintf('Rejected (%d)', n_reject), ...
                  sprintf('Solver Fail (%d)', n_fail), ...
                  sprintf('Pre-filtered (%d)', n_prefiltered)};
    pie(max(pie_data, 0.001), pie_labels);
    title('Data Disposition');

    sgtitle(sprintf('Clinical Batch V4: %d valid / %d total', n_valid, n_cases));

    fig_path = fullfile(output_dir, 'clinical_batch_v4_overview.png');
    save_figure_highres(gcf, fig_path);
    fprintf('Figure saved: %s\n', fig_path);

    wk_fields = {'C_art_SVPP','Rp_art_MAPflow','WK2E_resid_nrmse','WK3E_resid_nrmse'};
    if all(ismember(wk_fields, T.Properties.VariableNames))
        figure('Position', [80 80 1500 800], 'Name', 'Windkessel Diagnostics Overview');

        subplot(2,2,1);
        histogram(T.C_art_SVPP, 24, 'FaceColor', [0.25 0.55 0.85]);
        xlabel('C=SV/PP (mL/mmHg)'); ylabel('Count');
        title('Arterial Compliance Proxy'); grid on;

        subplot(2,2,2);
        scatter(T.Rp_art_MAPflow, T.MAP, 20, T.CO, 'filled', 'MarkerFaceAlpha', 0.6);
        colorbar; xlabel('Rp=MAP/mean(Qao) (mmHg*s/mL)'); ylabel('MAP (mmHg)');
        title('Resistance vs MAP (color=CO)'); grid on;

        subplot(2,2,3);
        scatter(T.C_art_SVPP, T.PP, 20, T.SV_lv, 'filled', 'MarkerFaceAlpha', 0.6);
        colorbar; xlabel('C=SV/PP (mL/mmHg)'); ylabel('Pulse Pressure (mmHg)');
        title('Compliance Proxy vs Pulse Pressure'); grid on;

        subplot(2,2,4);
        histogram(T.WK2E_resid_nrmse, 24, 'FaceColor', [0.30 0.65 0.45], 'FaceAlpha', 0.65); hold on;
        histogram(T.WK3E_resid_nrmse, 24, 'FaceColor', [0.85 0.45 0.25], 'FaceAlpha', 0.55);
        xlabel('Residual NRMSE'); ylabel('Count');
        legend('2E', '3E', 'Location', 'best');
        title('Windkessel Physics Residuals'); grid on;

        sgtitle('WPINN-Paper-Inspired Windkessel Diagnostics');

        wk_fig_path = fullfile(output_dir, 'windkessel_diagnostics_overview.png');
        save_figure_highres(gcf, wk_fig_path);
        fprintf('Figure saved: %s\n', wk_fig_path);
    end
end

fprintf('\n=== batch_run_clinical_v4 complete ===\n');
fprintf('Output directory: %s\n', output_dir);
fprintf('  timeseries/               - valid case waveform parquet files\n');
fprintf('  metrics/                  - valid case metrics parquet files\n');
fprintf('  metadata/                 - valid case metadata parquet files\n');
fprintf('  sim_runs_catalog.parquet  - master catalog of valid exported cases\n');
fprintf('  cases.csv                 - %d x %d\n', height(T), width(T));
fprintf('  all_summaries.mat         - debug / summary MAT file\n');

%% ========================================================================
%  Helper Functions
%% ========================================================================

function X = simple_lhs(n, d)
% Latin Hypercube Sampling (no Statistics Toolbox required).
% Returns n-by-d matrix with each column uniformly distributed in [0, 1].
    X = zeros(n, d);
    for j = 1:d
        perm = randperm(n);
        X(:, j) = (perm' - rand(n, 1)) / n;
    end
end

function [valid, reasons] = validate_clinical_output(summary, valid_ranges)
% Check whether simulation outputs fall within clinically acceptable ranges.
% Returns valid=true if ALL metrics are within bounds, plus a cell array
% of human-readable rejection reasons for any that fail.

    valid = true;
    reasons = {};

    fields = fieldnames(valid_ranges);
    for i = 1:numel(fields)
        fn = fields{i};
        if ~isfield(summary, fn)
            continue;
        end
        val = summary.(fn);
        rng = valid_ranges.(fn);

        if isnan(val) || isinf(val)
            valid = false;
            reasons{end+1} = sprintf('%s=NaN/Inf', fn); %#ok<AGROW>
        elseif val < rng(1) || val > rng(2)
            valid = false;
            reasons{end+1} = sprintf('%s=%.1f outside [%.1f,%.1f]', fn, val, rng(1), rng(2)); %#ok<AGROW>
        end
    end
end
