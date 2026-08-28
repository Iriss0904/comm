% =========================================================================
% validate_batch_vs_standard_v4.m
% Batch Data Accuracy Validation (V4 Valve Model)
% =========================================================================
% Picks one sample from the batch-generated cases.csv, re-runs the
% simulation with identical parameters using suit_data_ode_v4, and
% compares the batch output vs. the fresh re-run output.
%
% Produces:
%   - 28-metric comparison table (console + CSV)
%   - Bar chart: batch vs standard for key metrics
%   - Difference percentage chart
%   - Bland-Altman consistency scatter
%   - Waveform overlay (PV loop, aortic pressure, aortic flow)
% =========================================================================

clc; clear; close all;

% Ensure shared dependency functions remain discoverable after folder cleanup.
script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);

src_dir = fullfile(project_root, 'src');
dep_dir = fullfile(project_root, 'dependencies');

if exist(src_dir, 'dir')
    addpath(genpath(src_dir));
elseif exist(dep_dir, 'dir')
    addpath(genpath(dep_dir));
else
    error(['Could not find the helper-function folder. Expected either ', ...
           '"src/" or "dependencies/" in the repository root.']);
end

%% ==================== USER CONFIGURATION ====================

% Path to batch results directory (output of batch_run_clinical_v4.m).
% Change this to point to your actual batch output folder.
batch_dir = fullfile(project_root, 'clinical_batch_results_v4');

% Which row in cases.csv to validate (1 = first valid case)
case_row_idx = 1;

% Simulation precision (should match batch settings)
t_total  = 15;
n_points = 15000;

%% ==================== LOAD BATCH DATA ====================

batch_csv = fullfile(batch_dir, 'cases.csv');
batch_raw = fullfile(batch_dir, 'raw');

if ~exist(batch_csv, 'file')
    error('Batch CSV not found: %s\nRun batch_run_clinical_v4.m first.', batch_csv);
end

T = readtable(batch_csv);
n_cases = height(T);

if case_row_idx < 1 || case_row_idx > n_cases
    error('case_row_idx=%d out of range [1, %d]', case_row_idx, n_cases);
end

row = T(case_row_idx, :);
case_id = row.case_id;

fprintf('=========================================================\n');
fprintf(' Batch Data Accuracy Validation (V4)\n');
fprintf('=========================================================\n');
fprintf(' Sample: row %d (case_id=%d)\n', case_row_idx, case_id);
fprintf(' Params: Elv_max=%.3f, scale_factor=%.3f, HR=%d\n', ...
    row.param_Elv_max, row.param_scale_factor, row.param_HR);
fprintf('---------------------------------------------------------\n');

%% ==================== RE-RUN WITH suit_data_ode_v4 ====================

[summary_std, raw_std] = suit_data_ode_v4( ...
    row.param_Elv_max, row.param_scale_factor, ...
    'HR',           row.param_HR, ...
    'Erv_max',      row.param_Erv_max, ...
    'Rpulm_scale',  row.param_Rpulm_scale, ...
    'leak_mi',      row.param_leak_mi, ...
    'leak_ao',      row.param_leak_ao, ...
    'leak_ti',      row.param_leak_ti, ...
    'leak_po',      row.param_leak_po, ...
    'CQmi',         row.param_CQmi, ...
    'CQao',         row.param_CQao, ...
    'CQtri',        row.param_CQtri, ...
    'CQpo',         row.param_CQpo, ...
    't_total', t_total, 'n_points', n_points, ...
    'n_last_cycles', 3, 'verbose', true);

%% ==================== METRIC COMPARISON ====================

metric_pairs = {
    'SBP',      'SBP';
    'DBP',      'DBP';
    'MAP',      'MAP';
    'PP',       'PP';
    'sPAP',     'sPAP';
    'dPAP',     'dPAP';
    'mPAP',     'mPAP';
    'EDV_lv',   'EDV_lv';
    'ESV_lv',   'ESV_lv';
    'SV_lv',    'SV_lv';
    'EF_lv',    'EF_lv';
    'LVSP',     'LVSP';
    'LVEDP',    'LVEDP';
    'EDV_rv',   'EDV_rv';
    'ESV_rv',   'ESV_rv';
    'SV_rv',    'SV_rv';
    'EF_rv',    'EF_rv';
    'RVSP',     'RVSP';
    'RVDP',     'RVDP';
    'CO',       'CO';
    'CO_rv',    'CO_rv';
    'RAP',      'RAP';
    'LAP',      'LAP';
    'PCWP',     'PCWP';
    'SVR',      'SVR';
    'PVR',      'PVR';
    'SVR_dyn',  'SVR_dyn';
    'PVR_dyn',  'PVR_dyn';
};

n_metrics = size(metric_pairs, 1);
batch_vals = zeros(n_metrics, 1);
std_vals   = zeros(n_metrics, 1);
diff_vals  = zeros(n_metrics, 1);
diff_pct   = zeros(n_metrics, 1);
metric_names = metric_pairs(:, 1);

for k = 1:n_metrics
    fn = metric_pairs{k, 1};
    batch_vals(k) = row.(fn);
    std_vals(k)   = summary_std.(fn);
    diff_vals(k)  = std_vals(k) - batch_vals(k);
    if abs(batch_vals(k)) > 1e-6
        diff_pct(k) = 100 * diff_vals(k) / batch_vals(k);
    else
        diff_pct(k) = 0;
    end
end

%% ==================== PRINT COMPARISON TABLE ====================

fprintf('\n=== Metric Comparison (Batch vs Standard Re-run) ===\n');
fprintf('%-12s %12s %12s %12s %10s\n', 'Metric', 'Batch', 'Standard', 'Diff', 'Diff%');
fprintf('%s\n', repmat('-', 1, 62));

for k = 1:n_metrics
    fprintf('%-12s %12.4f %12.4f %12.4f %9.2f%%\n', ...
        metric_names{k}, batch_vals(k), std_vals(k), diff_vals(k), diff_pct(k));
end

max_abs_diff = max(abs(diff_vals));
max_abs_pct  = max(abs(diff_pct));
fprintf('%s\n', repmat('-', 1, 62));
fprintf('Max absolute diff: %.4f\n', max_abs_diff);
fprintf('Max relative diff: %.2f%%\n', max_abs_pct);

%% ==================== FIGURE 1: METRIC COMPARISON ====================

fig_overview = figure('Position', [50 50 1400 900], 'Name', 'Batch vs Standard Validation');

% 1.1 Key clinical metrics bar comparison
subplot(2, 2, 1);
key_idx = [1, 2, 3, 20, 21, 4, 10, 11];  % SBP, DBP, MAP, CO, CO_rv, PP, EF_lv, EF_rv
key_names = metric_names(key_idx);
x = 1:numel(key_idx);
w = 0.35;
bar(x - w/2, batch_vals(key_idx), w, 'FaceColor', [0.2 0.5 0.8], 'DisplayName', 'Batch');
hold on;
bar(x + w/2, std_vals(key_idx), w, 'FaceColor', [0.9 0.4 0.2], 'DisplayName', 'Standard');
set(gca, 'XTick', x, 'XTickLabel', key_names, 'XTickLabelRotation', 45);
ylabel('Value');
title('Key Clinical Metrics: Batch vs Standard Re-run');
legend('Location', 'northeast');
grid on;

% 1.2 Difference percentage
subplot(2, 2, 2);
bar(diff_pct, 'FaceColor', [0.4 0.6 0.4]);
set(gca, 'XTick', 1:n_metrics, 'XTickLabel', metric_names, 'XTickLabelRotation', 90);
ylabel('Difference (%)');
title('Relative Difference (Standard - Batch) / Batch * 100');
grid on;
yline(0, 'k--');

% 1.3 Bland-Altman style scatter
subplot(2, 2, 3);
plot(batch_vals, std_vals, 'bo', 'MarkerSize', 8, 'MarkerFaceColor', [0.3 0.6 0.9]);
hold on;
plot([min([batch_vals; std_vals]), max([batch_vals; std_vals])], ...
     [min([batch_vals; std_vals]), max([batch_vals; std_vals])], 'r--', 'LineWidth', 1.5);
xlabel('Batch Output');
ylabel('Standard Re-run Output');
title('Consistency: points on red line = perfect agreement');
grid on;
axis equal;

% 1.4 Standard re-run waveforms
subplot(2, 2, 4);
t_cyc = raw_std.t_cycle;
y_cyc = raw_std.y_cycle;
t_plot = t_cyc - t_cyc(1);
idx_3s = find(t_plot <= 3, 1, 'last');
if isempty(idx_3s), idx_3s = length(t_plot); end

yyaxis left;
plot(t_plot(1:idx_3s), y_cyc(1:idx_3s, 5), 'b-', 'LineWidth', 1.2);
hold on;
plot(t_plot(1:idx_3s), y_cyc(1:idx_3s, 13), 'r-', 'LineWidth', 1);
ylabel('Pressure (mmHg)');
yyaxis right;
plot(t_plot(1:idx_3s), y_cyc(1:idx_3s, 6), 'g-', 'LineWidth', 1);
ylabel('Flow (mL/s)');
xlabel('Time (s)');
legend('P_{LV}', 'P_{Aorta}', 'Q_{Aortic}', 'Location', 'best');
title('Standard Re-run: Pressure & Flow Waveforms');
grid on;

sgtitle(sprintf('Batch Validation: case_id=%d (Elv=%.2f, sf=%.2f, HR=%d)', ...
    case_id, row.param_Elv_max, row.param_scale_factor, row.param_HR));

%% ==================== FIGURE 2: WAVEFORM COMPARISON ====================

raw_mat = fullfile(batch_raw, sprintf('case_%04d.mat', case_id));

fig_waveforms = figure('Position', [100 100 1400 500], 'Name', 'Waveform Comparison');

if exist(raw_mat, 'file')
    raw_batch = load(raw_mat);
    t_batch = raw_batch.t_cycle;
    y_batch = raw_batch.y_cycle;
    t_batch_plot = t_batch - t_batch(1);

    subplot(1, 3, 1);
    plot(y_cyc(:, 4), y_cyc(:, 5), 'b-', 'LineWidth', 1.5); hold on;
    plot(y_batch(:, 4), y_batch(:, 5), 'r--', 'LineWidth', 1);
    xlabel('V_{LV} (mL)'); ylabel('P_{LV} (mmHg)');
    title('LV PV Loop'); legend('Standard', 'Batch'); grid on;
    apply_pv_loop_axes(gca, 'lv');

    subplot(1, 3, 2);
    plot(t_plot, y_cyc(:, 13), 'b-', 'LineWidth', 1.5); hold on;
    plot(t_batch_plot, y_batch(:, 13), 'r--', 'LineWidth', 1);
    xlabel('Time (s)'); ylabel('P_{Aorta} (mmHg)');
    title('Aortic Pressure'); legend('Standard', 'Batch'); grid on;
    xlim([0 min(3, max(t_plot))]);

    subplot(1, 3, 3);
    plot(t_plot, y_cyc(:, 6), 'b-', 'LineWidth', 1.5); hold on;
    plot(t_batch_plot, y_batch(:, 6), 'r--', 'LineWidth', 1);
    xlabel('Time (s)'); ylabel('Q_{Aortic} (mL/s)');
    title('Aortic Flow'); legend('Standard', 'Batch'); grid on;
    xlim([0 min(3, max(t_plot))]);
else
    subplot(1, 3, 1);
    plot(y_cyc(:, 4), y_cyc(:, 5), 'b-', 'LineWidth', 1.5);
    xlabel('V_{LV} (mL)'); ylabel('P_{LV} (mmHg)');
    title('LV PV Loop (Standard)'); grid on;
    apply_pv_loop_axes(gca, 'lv');

    subplot(1, 3, 2);
    plot(t_plot, y_cyc(:, 13), 'b-', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('P_{Aorta} (mmHg)');
    title('Aortic Pressure (Standard)'); grid on;
    xlim([0 min(3, max(t_plot))]);

    subplot(1, 3, 3);
    plot(t_plot, y_cyc(:, 6), 'b-', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('Q_{Aortic} (mL/s)');
    title('Aortic Flow (Standard)'); grid on;
    xlim([0 min(3, max(t_plot))]);
    fprintf('\nNote: raw/case_%04d.mat not found; showing standard re-run only.\n', case_id);
end

sgtitle('Waveform Comparison (Standard Re-run)');

%% ==================== SAVE RESULTS ====================

out_dir = fullfile(batch_dir, 'validation');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

T_compare = table(metric_names, batch_vals, std_vals, diff_vals, diff_pct, ...
    'VariableNames', {'Metric', 'Batch', 'Standard', 'Diff', 'DiffPct'});
writetable(T_compare, fullfile(out_dir, 'metric_comparison.csv'));

save_figure_highres(fig_waveforms, fullfile(out_dir, 'validation_waveforms.png'));
save_figure_highres(fig_overview, fullfile(out_dir, 'validation_overview.png'));

fprintf('\n=========================================================\n');
fprintf(' Validation complete. Results saved to: %s\n', out_dir);
fprintf('   metric_comparison.csv\n');
fprintf('   validation_overview.png\n');
fprintf('   validation_waveforms.png\n');
fprintf('=========================================================\n');
