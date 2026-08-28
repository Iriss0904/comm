% =========================================================================
% run_one_case.m
% Single-case simulation driver for the V4 cardiovascular model
% =========================================================================
% Purpose:
%   Lets a user manually set one virtual patient's 13 input parameters,
%   run the V4 simulation once, print the hemodynamic summary to the
%   terminal, and visualize representative waveforms / PV loops.
%
% Notes:
%   - This script does NOT save outputs to disk.
%   - Edit only the USER CONFIGURATION section below for normal use.
% =========================================================================

clc; clear; close all;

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
% Adjust the 13 model inputs here.
% Suggested ranges are the same order of magnitude used in the batch scripts.

% Ventricular contractility
Elv_max = 1.40;   % LV max elastance, suggested range: 0.5 to 2.5
Erv_max = 1.10;   % RV max elastance, suggested range: 0.3 to 2.0

% Vascular resistance scaling
scale_factor = 1.00;   % Systemic resistance scaling, suggested range: 0.5 to 1.8
Rpulm_scale  = 1.00;   % Pulmonary resistance scaling, suggested range: 0.35 to 2.0

% Heart rate
HR = 75;   % Heart rate in bpm, suggested range: 60 to 100

% Valve regurgitation severity
leak_mi = 0.02;   % Mitral regurgitation fraction, suggested range: 0.00 to 0.10
leak_ao = 0.01;   % Aortic regurgitation fraction, suggested range: 0.00 to 0.10
leak_ti = 0.02;   % Tricuspid regurgitation fraction, suggested range: 0.00 to 0.10
leak_po = 0.01;   % Pulmonic regurgitation fraction, suggested range: 0.00 to 0.10

% Valve flow coefficients
CQmi  = 250;   % Mitral valve flow coefficient, suggested range: 75 to 350
CQao  = 220;   % Aortic valve flow coefficient, suggested range: 60 to 300
CQtri = 280;   % Tricuspid valve flow coefficient, suggested range: 80 to 400
CQpo  = 240;   % Pulmonic valve flow coefficient, suggested range: 70 to 350

% Simulation controls
t_total       = 15;      % Total simulation time in seconds; use >= 15 for stable review
n_points      = 15000;   % Number of solver output points
n_last_cycles = 3;       % Number of final cardiac cycles used for summary metrics
verbose       = false;   % Set true to print extra solver information

%% ==================== RUN SIMULATION ====================

[summary, raw] = suit_data_ode_v4( ...
    Elv_max, scale_factor, ...
    'Erv_max',       Erv_max, ...
    'Rpulm_scale',   Rpulm_scale, ...
    'HR',            HR, ...
    'leak_mi',       leak_mi, ...
    'leak_ao',       leak_ao, ...
    'leak_ti',       leak_ti, ...
    'leak_po',       leak_po, ...
    'CQmi',          CQmi, ...
    'CQao',          CQao, ...
    'CQtri',         CQtri, ...
    'CQpo',          CQpo, ...
    't_total',       t_total, ...
    'n_points',      n_points, ...
    'n_last_cycles', n_last_cycles, ...
    'verbose',       verbose);

%% ==================== PRINT SUMMARY ====================

fprintf('\n=========================================================\n');
fprintf(' Single-Case V4 Simulation Summary\n');
fprintf('=========================================================\n');
fprintf('Inputs:\n');
fprintf('  Elv_max=%.3f, Erv_max=%.3f, scale_factor=%.3f, Rpulm_scale=%.3f\n', ...
    Elv_max, Erv_max, scale_factor, Rpulm_scale);
fprintf('  HR=%d bpm\n', HR);
fprintf('  leak_mi=%.3f, leak_ao=%.3f, leak_ti=%.3f, leak_po=%.3f\n', ...
    leak_mi, leak_ao, leak_ti, leak_po);
fprintf('  CQmi=%.1f, CQao=%.1f, CQtri=%.1f, CQpo=%.1f\n', ...
    CQmi, CQao, CQtri, CQpo);
fprintf('---------------------------------------------------------\n');
fprintf('Key outputs:\n');
fprintf('  SBP / DBP / MAP : %7.2f / %7.2f / %7.2f mmHg\n', summary.SBP, summary.DBP, summary.MAP);
fprintf('  CO / CO_rv      : %7.2f / %7.2f L/min\n', summary.CO, summary.CO_rv);
fprintf('  EF_lv / EF_rv   : %7.2f / %7.2f %%\n', summary.EF_lv, summary.EF_rv);
fprintf('  SV_lv / SV_rv   : %7.2f / %7.2f mL\n', summary.SV_lv, summary.SV_rv);
fprintf('  RAP / PCWP      : %7.2f / %7.2f mmHg\n', summary.RAP, summary.PCWP);
fprintf('  mPAP            : %7.2f mmHg\n', summary.mPAP);
fprintf('  SVR_dyn / PVR_dyn: %7.2f / %7.2f dyn*s*cm^-5\n', summary.SVR_dyn, summary.PVR_dyn);
fprintf('Windkessel diagnostics inspired by WPINN paper:\n');
fprintf('  C=SV/PP         : %7.3f mL/mmHg\n', summary.C_art_SVPP);
fprintf('  Rp=MAP/mean(Qao): %7.3f mmHg*s/mL\n', summary.Rp_art_MAPflow);
fprintf('  Zc=dP/dQ        : %7.3f mmHg*s/mL\n', summary.Zc_art_dPdQ);
fprintf('  2E resid RMSE/NRMSE: %7.2f / %7.3f\n', ...
    summary.WK2E_resid_rmse, summary.WK2E_resid_nrmse);
fprintf('  3E resid RMSE/NRMSE: %7.2f / %7.3f\n', ...
    summary.WK3E_resid_rmse, summary.WK3E_resid_nrmse);
fprintf('  Beat-to-beat C / Rp: %7.3f +/- %.3f, %7.3f +/- %.3f (%d beats)\n', ...
    summary.C_art_b2b_mean, summary.C_art_b2b_std, ...
    summary.Rp_art_b2b_mean, summary.Rp_art_b2b_std, summary.WK_n_beats);
fprintf('  Solve time      : %7.3f s\n', raw.solve_time);
fprintf('=========================================================\n\n');

disp('Full summary struct:');
disp(summary);

%% ==================== PREPARE PLOTS ====================

t_cycle = raw.t_cycle;
y_cycle = raw.y_cycle;
t_plot = t_cycle - t_cycle(1);

P_la  = y_cycle(:, 2);
Q_mi  = y_cycle(:, 3);
V_lv  = y_cycle(:, 4);
P_lv  = y_cycle(:, 5);
Q_ao  = y_cycle(:, 6);
P_ra  = y_cycle(:, 8);
Q_ti  = y_cycle(:, 9);
V_rv  = y_cycle(:, 10);
P_rv  = y_cycle(:, 11);
Q_po  = y_cycle(:, 12);
P_sas = y_cycle(:, 13);
P_pas = y_cycle(:, 19);

t_window = min(3, max(t_plot));

%% ==================== VISUALIZATION ====================

figure('Name', 'V4 Single Case Overview', 'Position', [80 80 1500 850]);

subplot(2, 3, 1);
plot(V_lv, P_lv, 'b-', 'LineWidth', 1.5);
xlabel('LV Volume (mL)');
ylabel('LV Pressure (mmHg)');
title(sprintf('LV PV Loop (EF_{LV}=%.1f%%)', summary.EF_lv));
grid on;
apply_pv_loop_axes(gca, 'lv');

subplot(2, 3, 2);
plot(V_rv, P_rv, 'm-', 'LineWidth', 1.5);
xlabel('RV Volume (mL)');
ylabel('RV Pressure (mmHg)');
title(sprintf('RV PV Loop (EF_{RV}=%.1f%%)', summary.EF_rv));
grid on;
apply_pv_loop_axes(gca, 'rv');

subplot(2, 3, 3);
plot(t_plot, P_lv,  'b-', 'LineWidth', 1.3); hold on;
plot(t_plot, P_sas, 'r-', 'LineWidth', 1.2);
plot(t_plot, P_la,  'g-', 'LineWidth', 1.0);
plot(t_plot, P_rv,  'm-', 'LineWidth', 1.0);
plot(t_plot, P_pas, 'c-', 'LineWidth', 1.0);
plot(t_plot, P_ra,  'k-', 'LineWidth', 1.0);
xlabel('Time (s)');
ylabel('Pressure (mmHg)');
title('Pressure Waveforms');
legend('P_{LV}', 'P_{Aorta}', 'P_{LA}', 'P_{RV}', 'P_{PA}', 'P_{RA}', 'Location', 'best');
grid on;
xlim([0 t_window]);

subplot(2, 3, 4);
plot(t_plot, Q_ao, 'r-', 'LineWidth', 1.4); hold on;
plot(t_plot, Q_mi, 'b-', 'LineWidth', 1.4);
yline(0, 'k--', 'LineWidth', 0.8);
xlabel('Time (s)');
ylabel('Flow (mL/s)');
title('Left-Heart Valve Flows');
legend('Q_{Aortic}', 'Q_{Mitral}', 'Location', 'best');
grid on;
xlim([0 t_window]);

subplot(2, 3, 5);
plot(t_plot, Q_po, 'm-', 'LineWidth', 1.4); hold on;
plot(t_plot, Q_ti, 'c-', 'LineWidth', 1.4);
yline(0, 'k--', 'LineWidth', 0.8);
xlabel('Time (s)');
ylabel('Flow (mL/s)');
title('Right-Heart Valve Flows');
legend('Q_{Pulmonary}', 'Q_{Tricuspid}', 'Location', 'best');
grid on;
xlim([0 t_window]);

subplot(2, 3, 6);
metrics = categorical({'SBP', 'DBP', 'MAP', 'CO', 'EF_{LV}', 'EF_{RV}', 'mPAP', 'PCWP'});
metric_vals = [summary.SBP, summary.DBP, summary.MAP, summary.CO, ...
               summary.EF_lv, summary.EF_rv, summary.mPAP, summary.PCWP];
bar(metrics, metric_vals, 'FaceColor', [0.25 0.55 0.85]);
ylabel('Value');
title('Selected Summary Metrics');
grid on;

sgtitle('V4 Single-Case Simulation');

if isfield(raw, 'windkessel')
    wk = raw.windkessel;

    figure('Name', 'WPINN-Inspired Windkessel Diagnostics', 'Position', [120 120 1350 420]);

    subplot(1, 3, 1);
    yyaxis left;
    plot(t_plot, P_sas, 'r-', 'LineWidth', 1.2);
    ylabel('Aortic Pressure (mmHg)');
    yyaxis right;
    plot(t_plot, Q_ao, 'b-', 'LineWidth', 1.1);
    ylabel('Aortic Flow (mL/s)');
    xlabel('Time (s)');
    title('Pressure and Flow Inputs');
    grid on;
    xlim([0 t_window]);

    subplot(1, 3, 2);
    bar([summary.WK2E_resid_nrmse, summary.WK3E_resid_nrmse], ...
        'FaceColor', [0.25 0.55 0.85]);
    set(gca, 'XTickLabel', {'2E', '3E'});
    ylabel('Residual NRMSE');
    title('Windkessel Physics Residual');
    grid on;

    subplot(1, 3, 3);
    if isfield(wk, 'beats') && isfield(wk.beats, 'C_art_SVPP') && ~isempty(wk.beats.C_art_SVPP)
        beat_mid = (wk.beats.t_start + wk.beats.t_end) / 2 - t_cycle(1);
        yyaxis left;
        plot(beat_mid, wk.beats.C_art_SVPP, 'o-', 'LineWidth', 1.2);
        ylabel('C=SV/PP (mL/mmHg)');
        yyaxis right;
        plot(beat_mid, wk.beats.Rp_art_MAPflow, 's-', 'LineWidth', 1.2);
        ylabel('Rp=MAP/mean(Qao) (mmHg*s/mL)');
        xlabel('Time (s)');
        title('Beat-to-Beat Parameters');
        grid on;
    else
        axis off;
        text(0.05, 0.55, 'No complete beat windows available', 'FontSize', 11);
    end

    sgtitle('Paper-Borrowed Windkessel Diagnostics');
end
