function [summary, raw] = suit_data_ode_v4(Elv_max, scale_factor, varargin)
% =========================================================================
% suit_data_ode_v4.m
% =========================================================================
% Full cardiovascular simulation (V4 LSE + generalized logistic valve)
% with hemodynamic summary computation.
% Interface is identical to suit_data_ode_regurg (V3); internal valve
% core replaced with the V4 formulation.
%
% Usage:
%   [summary, raw] = suit_data_ode_v4(Elv_max, scale_factor)
%   [summary, raw] = suit_data_ode_v4(Elv_max, scale_factor, 'HR', 75, ...)
%
% Required inputs:
%   Elv_max       - LV max elastance (contractility), 0.5 to 2.5
%   scale_factor  - Systemic vascular resistance scaling, 0.5 to 1.8
%
% Optional Name-Value pairs:
%   'HR'            - Heart rate (bpm), default 75
%   'Erv_max'       - RV max elastance, default 1.15
%   'Rpulm_scale'   - Pulmonary resistance scaling, default 1.0
%   'leak_mi'       - Mitral regurgitation fraction (0 to 0.10), default 0.02
%   'leak_ao'       - Aortic regurgitation fraction (0 to 0.10), default 0.02
%   'leak_ti'       - Tricuspid regurgitation fraction (0 to 0.10), default 0.02
%   'leak_po'       - Pulmonic regurgitation fraction (0 to 0.10), default 0.02
%   'CQmi'          - Mitral flow coefficient (A_max = CQ/Cd), default 350
%   'CQao'          - Aortic flow coefficient, default 300
%   'CQtri'         - Tricuspid flow coefficient, default 400
%   'CQpo'          - Pulmonic flow coefficient, default 350
%   't_total'       - Total simulation time (s), default 10
%   'n_points'      - Number of output points, default 10000
%   'n_last_cycles' - Number of final cycles for summary, default 3
%   'verbose'       - Print solver info, default false
%
% Internal V4 parameter mapping (automatic, transparent to user):
%   Cd     = 50          (global discharge coefficient, fixed)
%   k      = 30          (LSE smoothing sharpness, fixed)
%   A_max  = CQ / Cd     (derived from CQ, equivalent to V3)
%   A_leak = leak * A_max (derived from leak, controls regurgitation)
%   B_v/M_v/nu = 5/0/1   (generalized logistic shape params, fixed)
%
% Outputs:
%   summary - struct with all hemodynamic summary scalars (incl. input param labels)
%   raw     - struct
%             .t_cycle    - extracted last-cycle time vector
%             .y_cycle    - extracted last-cycle waveforms (N x 24)
%             .t_full     - full simulation time vector
%             .y_full     - full simulation waveforms
%             .params     - parameter struct
%             .var_names  - 24-element variable name list
%             .solve_time - wall-clock solve time (s)
%
% See also: parameter_references.md for clinical range sources.
% =========================================================================


%% ==================== Parse Input Arguments ====================
p = inputParser;
addRequired(p, 'Elv_max',       @isnumeric);
addRequired(p, 'scale_factor',  @isnumeric);
addParameter(p, 'HR',           75,    @isnumeric);
addParameter(p, 'leak_mi',      0.02,  @isnumeric);
addParameter(p, 'leak_ao',      0.02,  @isnumeric);
addParameter(p, 'leak_ti',      0.02,  @isnumeric);
addParameter(p, 'leak_po',      0.02,  @isnumeric);
addParameter(p, 'Erv_max',      1.15,  @isnumeric);
addParameter(p, 'Rpulm_scale',  1.0,   @isnumeric);
addParameter(p, 'CQmi',         350,   @isnumeric);
addParameter(p, 'CQao',         300,   @isnumeric);
addParameter(p, 'CQtri',        400,   @isnumeric);
addParameter(p, 'CQpo',         350,   @isnumeric);
addParameter(p, 't_total',      10,    @isnumeric);
addParameter(p, 'n_points',     10000, @isnumeric);
addParameter(p, 'n_last_cycles',3,     @isnumeric);
addParameter(p, 'verbose',      false, @islogical);
parse(p, Elv_max, scale_factor, varargin{:});
opt = p.Results;


%% ==================== Build Parameter Struct ====================
params = struct();

% --- Core physiological parameters ---
params.Elv_max      = opt.Elv_max;
params.scale_factor = opt.scale_factor;
params.HR           = opt.HR;

% --- V4 fixed kernel parameters ---
params.k  = 30;    % LSE smoothing sharpness (10 to 50)
params.Cd = 50;    % Global discharge coefficient

% --- V4 valve parameter mapping: CQ + leak -> valve_params = [A_leak, A_max, B_v, M_v, nu] ---
Cd   = params.Cd;
B_v  = 5;
M_v  = 0;
nu   = 1;

A_max_mi  = opt.CQmi  / Cd;
A_max_ao  = opt.CQao  / Cd;
A_max_ti  = opt.CQtri / Cd;
A_max_po  = opt.CQpo  / Cd;

A_leak_mi = opt.leak_mi * A_max_mi;
A_leak_ao = opt.leak_ao * A_max_ao;
A_leak_ti = opt.leak_ti * A_max_ti;
A_leak_po = opt.leak_po * A_max_po;

params.valve_mi = [A_leak_mi, A_max_mi, B_v, M_v, nu];
params.valve_ao = [A_leak_ao, A_max_ao, B_v, M_v, nu];
params.valve_ti = [A_leak_ti, A_max_ti, B_v, M_v, nu];
params.valve_po = [A_leak_po, A_max_po, B_v, M_v, nu];

% --- Fixed elastance parameters ---
params.Ela_max  = 0.25;
params.Ela_min  = 0.15;
params.Elv_min  = 0.085;
params.Era_max  = 0.25;
params.Era_min  = 0.15;
params.Erv_max  = opt.Erv_max;
params.Erv_min  = 0.07;

% --- Baseline vascular resistances ---
params.Rsat_base   = 0.05;
params.Rsar_base   = 0.5;
params.Rscp_base   = 0.52;
params.Rpulm_scale = opt.Rpulm_scale;

% --- Cardiac cycle timing ---
params.RR  = 60 / params.HR;
params.Tac = 0.875 * params.RR;
params.Tme = 0.3  * sqrt(params.RR);
params.Tce = 1.5  * params.Tme;

if opt.verbose
    fprintf('=== suit_data_ode_v4: Elv_max=%.2f, scale_factor=%.2f, HR=%d ===\n', ...
        opt.Elv_max, opt.scale_factor, opt.HR);
    fprintf('  valve_mi: A_leak=%.3f, A_max=%.2f\n', A_leak_mi, A_max_mi);
    fprintf('  valve_ao: A_leak=%.3f, A_max=%.2f\n', A_leak_ao, A_max_ao);
end


%% ==================== 24-Dimensional State Variable Names ====================
var_names = {'V_la','P_la','Q_mi', ...
             'V_lv','P_lv','Q_ao', ...
             'V_ra','P_ra','Q_ti', ...
             'V_rv','P_rv','Q_po', ...
             'P_sas','Q_sas','P_sat','Q_sat', ...
             'P_svn','Q_svn', ...
             'P_pas','Q_pas','P_pat','Q_pat', ...
             'P_pvn','Q_pvn'};


%% ==================== Stage 1: fsolve Initial Conditions ====================
ic_guess = [60; 0; 0; 130; 0; 0; 39; 0; 0; 110; 0; 0; ...
            100; 0; 100; 0; 10; 0; 20; 0; 20; 0; 10; 0];

alg_func    = @(y) cardiac_alg_v4(y, params);
fsolve_opts = optimoptions('fsolve', 'Display', 'off', 'FunctionTolerance', 1e-12);
[X, ~, exitflag] = fsolve(alg_func, ic_guess, fsolve_opts);
if exitflag <= 0
    warning('suit_data_v4:fsolve', ...
        'fsolve convergence issue (Elv_max=%.2f, sf=%.2f)', ...
        opt.Elv_max, opt.scale_factor);
end


%% ==================== Stage 2: decic ====================
dae_func = @(t, y, yp) cardiac_dae_v4(t, y, yp, params);
yp0 = zeros(24, 1);
[y0, yp0] = decic(dae_func, 0, X, ic_guess, yp0, yp0);


%% ==================== Stage 3: ode15i Integration ====================
tspan    = linspace(0, opt.t_total, opt.n_points);
jac_func = @(t, y, yp) cardiac_jacobians_v4(t, y, yp, params);

ode_opts = odeset(...
    'RelTol',      1e-4, ...
    'AbsTol',      1e-6, ...
    'MaxStep',     0.01, ...
    'InitialStep', 1e-5, ...
    'Jacobian',    jac_func);

tic;
[t, y] = ode15i(dae_func, tspan, y0, yp0, ode_opts);
solve_time = toc;

if opt.verbose
    fprintf('  Solve complete: %.2f s, %d points, final t=%.3f s\n', solve_time, length(t), t(end));
end

if t(end) < opt.t_total * 0.9
    warning('suit_data_v4:earlyStop', ...
        'Integration terminated early at t=%.3f (Elv_max=%.2f, sf=%.2f)', ...
        t(end), opt.Elv_max, opt.scale_factor);
end


%% ==================== Extract Last n_last_cycles Cycles ====================
RR       = params.RR;
n_cycles = opt.n_last_cycles;
t_cut    = t(end) - n_cycles * RR;

if t_cut < t(end) * 0.4
    t_cut = t(end) * 0.4;
    if opt.verbose
        fprintf('  Warning: extraction window too short, falling back to last 60%% of data\n');
    end
end

idx_cut = find(t >= t_cut, 1, 'first');
t_cycle = t(idx_cut:end);
y_cycle = y(idx_cut:end, :);


%% ==================== Compute Hemodynamic Summary ====================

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
P_svn = y_cycle(:, 17);
P_pas = y_cycle(:, 19);
P_pvn = y_cycle(:, 23);

dt_total = t_cycle(end) - t_cycle(1);

% Systemic Pressures
SBP = max(P_sas);
DBP = min(P_sas);
MAP = trapz(t_cycle, P_sas) / dt_total;
PP  = SBP - DBP;

% Pulmonary Pressures
sPAP = max(P_pas);
dPAP = min(P_pas);
mPAP = trapz(t_cycle, P_pas) / dt_total;

% LV Function
EDV_lv = max(V_lv);
ESV_lv = min(V_lv);
SV_lv  = EDV_lv - ESV_lv;
EF_lv  = SV_lv / EDV_lv * 100;

% RV Function
EDV_rv = max(V_rv);
ESV_rv = min(V_rv);
SV_rv  = EDV_rv - ESV_rv;
EF_rv  = SV_rv / EDV_rv * 100;

% Cardiac Output
CO    = trapz(t_cycle, Q_ao) / dt_total * 60 / 1000;
CO_rv = trapz(t_cycle, Q_po) / dt_total * 60 / 1000;
HR_actual = params.HR;

% Filling Pressures
RAP  = trapz(t_cycle, P_ra) / dt_total;
LAP  = trapz(t_cycle, P_la) / dt_total;
PCWP = LAP;

% RV / LV Pressures
RVSP  = max(P_rv);
RVDP  = min(P_rv);
LVSP  = max(P_lv);
LVEDP = P_lv(V_lv == max(V_lv));
LVEDP = LVEDP(1);

% Vascular Resistances
if CO > 0.01
    SVR     = (MAP - RAP) / CO;
    PVR     = (mPAP - PCWP) / CO;
    SVR_dyn = SVR * 80;
    PVR_dyn = PVR * 80;
else
    SVR = NaN; PVR = NaN; SVR_dyn = NaN; PVR_dyn = NaN;
end

% Additional Indices
SW_lv     = abs(trapz(V_lv, P_lv));
mean_Psvn = trapz(t_cycle, P_svn) / dt_total;
mean_Ppvn = trapz(t_cycle, P_pvn) / dt_total;

% Valve Regurgitation Metrics
[RF_mi, RegVol_mi] = calc_regurg_fraction(t_cycle, Q_mi);
[RF_ao, RegVol_ao] = calc_regurg_fraction(t_cycle, Q_ao);
[RF_ti, RegVol_ti] = calc_regurg_fraction(t_cycle, Q_ti);
[RF_po, RegVol_po] = calc_regurg_fraction(t_cycle, Q_po);

% WPINN-paper-inspired Windkessel diagnostics. These are post-processing
% metrics only; they do not alter the DAE dynamics.
wk_diag = calc_windkessel_diagnostics(t_cycle, P_sas, Q_ao, V_lv, params.RR);


%% ==================== Assemble Summary Struct ====================
summary = struct();
summary.param_Elv_max      = opt.Elv_max;
summary.param_scale_factor = opt.scale_factor;
summary.param_HR           = opt.HR;
summary.param_leak_mi      = opt.leak_mi;
summary.param_leak_ao      = opt.leak_ao;
summary.param_leak_ti      = opt.leak_ti;
summary.param_leak_po      = opt.leak_po;
summary.param_Erv_max      = opt.Erv_max;
summary.param_Rpulm_scale  = opt.Rpulm_scale;
summary.param_CQmi         = opt.CQmi;
summary.param_CQao         = opt.CQao;
summary.param_CQtri        = opt.CQtri;
summary.param_CQpo         = opt.CQpo;

% Systemic
summary.SBP = SBP;
summary.DBP = DBP;
summary.MAP = MAP;
summary.PP  = PP;

% Pulmonary
summary.sPAP = sPAP;
summary.dPAP = dPAP;
summary.mPAP = mPAP;

% LV
summary.EDV_lv = EDV_lv;
summary.ESV_lv = ESV_lv;
summary.SV_lv  = SV_lv;
summary.EF_lv  = EF_lv;
summary.LVSP   = LVSP;
summary.LVEDP  = LVEDP;
summary.SW_lv  = SW_lv;

% RV
summary.EDV_rv = EDV_rv;
summary.ESV_rv = ESV_rv;
summary.SV_rv  = SV_rv;
summary.EF_rv  = EF_rv;
summary.RVSP   = RVSP;
summary.RVDP   = RVDP;

% Cardiac Output
summary.CO    = CO;
summary.CO_rv = CO_rv;
summary.HR    = HR_actual;

% Filling Pressures
summary.RAP  = RAP;
summary.LAP  = LAP;
summary.PCWP = PCWP;

% Resistances
summary.SVR     = SVR;
summary.PVR     = PVR;
summary.SVR_dyn = SVR_dyn;
summary.PVR_dyn = PVR_dyn;

% Venous pressures
summary.mean_Psvn = mean_Psvn;
summary.mean_Ppvn = mean_Ppvn;

% Regurgitation
summary.RF_mi     = RF_mi;
summary.RF_ao     = RF_ao;
summary.RF_ti     = RF_ti;
summary.RF_po     = RF_po;
summary.RegVol_mi = RegVol_mi;
summary.RegVol_ao = RegVol_ao;
summary.RegVol_ti = RegVol_ti;
summary.RegVol_po = RegVol_po;

% Windkessel diagnostics inspired by Osman/Jafari et al. WPINN paper
summary.mean_Qao              = wk_diag.mean_Qao;
summary.C_art_SVPP            = wk_diag.C_art_SVPP;
summary.Rp_art_MAPflow        = wk_diag.Rp_art_MAPflow;
summary.Zc_art_dPdQ           = wk_diag.Zc_art_dPdQ;
summary.WK2E_resid_rmse       = wk_diag.WK2E_resid_rmse;
summary.WK2E_resid_nrmse      = wk_diag.WK2E_resid_nrmse;
summary.WK3E_resid_rmse       = wk_diag.WK3E_resid_rmse;
summary.WK3E_resid_nrmse      = wk_diag.WK3E_resid_nrmse;
summary.WK_n_beats            = wk_diag.n_beats;
summary.C_art_b2b_mean        = wk_diag.C_art_b2b_mean;
summary.C_art_b2b_std         = wk_diag.C_art_b2b_std;
summary.Rp_art_b2b_mean       = wk_diag.Rp_art_b2b_mean;
summary.Rp_art_b2b_std        = wk_diag.Rp_art_b2b_std;
summary.WK2E_b2b_rmse_mean    = wk_diag.WK2E_b2b_rmse_mean;
summary.WK2E_b2b_rmse_std     = wk_diag.WK2E_b2b_rmse_std;
summary.WK2E_b2b_nrmse_mean   = wk_diag.WK2E_b2b_nrmse_mean;
summary.WK2E_b2b_nrmse_std    = wk_diag.WK2E_b2b_nrmse_std;
summary.WK3E_b2b_rmse_mean    = wk_diag.WK3E_b2b_rmse_mean;
summary.WK3E_b2b_rmse_std     = wk_diag.WK3E_b2b_rmse_std;
summary.WK3E_b2b_nrmse_mean   = wk_diag.WK3E_b2b_nrmse_mean;
summary.WK3E_b2b_nrmse_std    = wk_diag.WK3E_b2b_nrmse_std;


%% ==================== Assemble Raw Struct ====================
raw = struct();
raw.t_cycle    = t_cycle;
raw.y_cycle    = y_cycle;
raw.t_full     = t;
raw.y_full     = y;
raw.params     = params;
raw.var_names  = var_names;
raw.solve_time = solve_time;
raw.windkessel = wk_diag;

if opt.verbose
    fprintf('  Summary: SBP/DBP=%.0f/%.0f, CO=%.2f L/min, EF=%.1f%%\n', ...
        SBP, DBP, CO, EF_lv);
end

end


%% ========================================================================
%  Helper: Regurgitation Fraction Calculation
%% ========================================================================
function [RF, RegVol] = calc_regurg_fraction(t, Q)
    dt_total = t(end) - t(1);
    Q_fwd    = max(Q, 0);
    Q_rev    = min(Q, 0);
    vol_fwd  = trapz(t, Q_fwd);
    vol_rev  = abs(trapz(t, Q_rev));
    if vol_fwd > 0.01
        RF = vol_rev / vol_fwd * 100;
    else
        RF = 0;
    end
    RegVol = vol_rev;
end


%% ========================================================================
%  Helper: WPINN-Paper-Inspired Windkessel Diagnostics
%% ========================================================================
function wk = calc_windkessel_diagnostics(t, P_art, Q_in, V_lv, RR)
%CALC_WINDKESSEL_DIAGNOSTICS Derive 2E/3E Windkessel interpretability metrics.
% Uses the paper-style relationships C=SV/PP and Rp=mean(P)/mean(I), then
% evaluates the 2E and 3E Windkessel ODE residuals as a physics-QC signal.

    wk = init_wk_diag();

    t     = t(:);
    P_art = P_art(:);
    Q_in  = Q_in(:);
    V_lv  = V_lv(:);

    if numel(t) < 5 || numel(P_art) ~= numel(t) || ...
            numel(Q_in) ~= numel(t) || numel(V_lv) ~= numel(t) || ...
            ~isfinite(RR) || RR <= 0 || t(end) <= t(1)
        return;
    end

    win = calc_wk_window(t, P_art, Q_in, V_lv);
    wk.mean_Qao         = win.mean_Qao;
    wk.C_art_SVPP       = win.C_art_SVPP;
    wk.Rp_art_MAPflow   = win.Rp_art_MAPflow;
    wk.Zc_art_dPdQ      = win.Zc_art_dPdQ;
    wk.WK2E_resid_rmse  = win.WK2E_resid_rmse;
    wk.WK2E_resid_nrmse = win.WK2E_resid_nrmse;
    wk.WK3E_resid_rmse  = win.WK3E_resid_rmse;
    wk.WK3E_resid_nrmse = win.WK3E_resid_nrmse;
    wk.t                = t;
    wk.residual_2e      = win.residual_2e;
    wk.residual_3e      = win.residual_3e;

    beat_idx = [];
    beat_t0  = [];
    beat_t1  = [];
    beat_C   = [];
    beat_Rp  = [];
    beat_Zc  = [];
    beat_rmse_2e  = [];
    beat_nrmse_2e = [];
    beat_rmse_3e  = [];
    beat_nrmse_3e = [];
    beat_MAP = [];
    beat_PP  = [];
    beat_SV  = [];

    first_cycle = ceil(t(1) / RR);
    last_cycle  = floor(t(end) / RR) - 1;

    for c = first_cycle:last_cycle
        t0 = c * RR;
        t1 = (c + 1) * RR;
        mask = (t >= t0) & (t <= t1);
        if sum(mask) < 5 || (max(t(mask)) - min(t(mask))) < 0.5 * RR
            continue;
        end

        b = calc_wk_window(t(mask), P_art(mask), Q_in(mask), V_lv(mask));
        beat_idx(end+1, 1) = c; %#ok<AGROW>
        beat_t0(end+1, 1)  = t0; %#ok<AGROW>
        beat_t1(end+1, 1)  = t1; %#ok<AGROW>
        beat_C(end+1, 1)   = b.C_art_SVPP; %#ok<AGROW>
        beat_Rp(end+1, 1)  = b.Rp_art_MAPflow; %#ok<AGROW>
        beat_Zc(end+1, 1)  = b.Zc_art_dPdQ; %#ok<AGROW>
        beat_rmse_2e(end+1, 1)  = b.WK2E_resid_rmse; %#ok<AGROW>
        beat_nrmse_2e(end+1, 1) = b.WK2E_resid_nrmse; %#ok<AGROW>
        beat_rmse_3e(end+1, 1)  = b.WK3E_resid_rmse; %#ok<AGROW>
        beat_nrmse_3e(end+1, 1) = b.WK3E_resid_nrmse; %#ok<AGROW>
        beat_MAP(end+1, 1) = b.MAP; %#ok<AGROW>
        beat_PP(end+1, 1)  = b.PP; %#ok<AGROW>
        beat_SV(end+1, 1)  = b.SV; %#ok<AGROW>
    end

    wk.n_beats = numel(beat_idx);
    wk.beats = struct( ...
        'cycle_index', beat_idx, ...
        't_start', beat_t0, ...
        't_end', beat_t1, ...
        'MAP', beat_MAP, ...
        'PP', beat_PP, ...
        'SV', beat_SV, ...
        'C_art_SVPP', beat_C, ...
        'Rp_art_MAPflow', beat_Rp, ...
        'Zc_art_dPdQ', beat_Zc, ...
        'WK2E_resid_rmse', beat_rmse_2e, ...
        'WK2E_resid_nrmse', beat_nrmse_2e, ...
        'WK3E_resid_rmse', beat_rmse_3e, ...
        'WK3E_resid_nrmse', beat_nrmse_3e);

    wk.C_art_b2b_mean      = finite_mean(beat_C);
    wk.C_art_b2b_std       = finite_std(beat_C);
    wk.Rp_art_b2b_mean     = finite_mean(beat_Rp);
    wk.Rp_art_b2b_std      = finite_std(beat_Rp);
    wk.WK2E_b2b_rmse_mean  = finite_mean(beat_rmse_2e);
    wk.WK2E_b2b_rmse_std   = finite_std(beat_rmse_2e);
    wk.WK2E_b2b_nrmse_mean = finite_mean(beat_nrmse_2e);
    wk.WK2E_b2b_nrmse_std  = finite_std(beat_nrmse_2e);
    wk.WK3E_b2b_rmse_mean  = finite_mean(beat_rmse_3e);
    wk.WK3E_b2b_rmse_std   = finite_std(beat_rmse_3e);
    wk.WK3E_b2b_nrmse_mean = finite_mean(beat_nrmse_3e);
    wk.WK3E_b2b_nrmse_std  = finite_std(beat_nrmse_3e);
end


function wk = init_wk_diag()
    wk = struct( ...
        'mean_Qao', NaN, ...
        'C_art_SVPP', NaN, ...
        'Rp_art_MAPflow', NaN, ...
        'Zc_art_dPdQ', NaN, ...
        'WK2E_resid_rmse', NaN, ...
        'WK2E_resid_nrmse', NaN, ...
        'WK3E_resid_rmse', NaN, ...
        'WK3E_resid_nrmse', NaN, ...
        'n_beats', 0, ...
        'C_art_b2b_mean', NaN, ...
        'C_art_b2b_std', NaN, ...
        'Rp_art_b2b_mean', NaN, ...
        'Rp_art_b2b_std', NaN, ...
        'WK2E_b2b_rmse_mean', NaN, ...
        'WK2E_b2b_rmse_std', NaN, ...
        'WK2E_b2b_nrmse_mean', NaN, ...
        'WK2E_b2b_nrmse_std', NaN, ...
        'WK3E_b2b_rmse_mean', NaN, ...
        'WK3E_b2b_rmse_std', NaN, ...
        'WK3E_b2b_nrmse_mean', NaN, ...
        'WK3E_b2b_nrmse_std', NaN, ...
        't', [], ...
        'residual_2e', [], ...
        'residual_3e', []);
    wk.beats = init_wk_beats();
end


function beats = init_wk_beats()
    beats = struct( ...
        'cycle_index', [], ...
        't_start', [], ...
        't_end', [], ...
        'MAP', [], ...
        'PP', [], ...
        'SV', [], ...
        'C_art_SVPP', [], ...
        'Rp_art_MAPflow', [], ...
        'Zc_art_dPdQ', [], ...
        'WK2E_resid_rmse', [], ...
        'WK2E_resid_nrmse', [], ...
        'WK3E_resid_rmse', [], ...
        'WK3E_resid_nrmse', []);
end


function out = calc_wk_window(t, P_art, Q_in, V_lv)
    out = struct();
    duration = t(end) - t(1);
    out.SBP = max(P_art);
    out.DBP = min(P_art);
    out.MAP = trapz(t, P_art) / duration;
    out.PP  = out.SBP - out.DBP;
    out.SV  = max(V_lv) - min(V_lv);
    out.mean_Qao = trapz(t, Q_in) / duration;

    out.C_art_SVPP = NaN;
    if isfinite(out.SV) && isfinite(out.PP) && out.PP > 1e-9
        out.C_art_SVPP = out.SV / out.PP;
    end

    out.Rp_art_MAPflow = NaN;
    if isfinite(out.MAP) && isfinite(out.mean_Qao) && out.mean_Qao > 1e-9
        out.Rp_art_MAPflow = out.MAP / out.mean_Qao;
    end

    dPdt = gradient(P_art, t);
    dQdt = gradient(Q_in, t);

    out.Zc_art_dPdQ = NaN;
    max_dQdt = max(abs(dQdt));
    if isfinite(max_dQdt) && max_dQdt > 1e-9
        out.Zc_art_dPdQ = max(abs(dPdt)) / max_dQdt;
    end

    [out.WK2E_resid_rmse, out.WK2E_resid_nrmse, out.residual_2e] = ...
        calc_wk2e_residual(P_art, Q_in, dPdt, out.C_art_SVPP, out.Rp_art_MAPflow);

    [out.WK3E_resid_rmse, out.WK3E_resid_nrmse, out.residual_3e] = ...
        calc_wk3e_residual(P_art, Q_in, dPdt, dQdt, out.C_art_SVPP, ...
        out.Rp_art_MAPflow, out.Zc_art_dPdQ);
end


function [rmse, nrmse, residual] = calc_wk2e_residual(P_art, Q_in, dPdt, C_art, Rp_art)
    residual = NaN(size(P_art));
    rmse = NaN;
    nrmse = NaN;

    if ~isfinite(C_art) || ~isfinite(Rp_art) || Rp_art <= 0
        return;
    end

    residual = P_art ./ Rp_art + C_art .* dPdt - Q_in;
    rmse = sqrt(mean(residual .^ 2));
    nrmse = normalize_residual_rmse(rmse, Q_in);
end


function [rmse, nrmse, residual] = calc_wk3e_residual(P_art, Q_in, dPdt, dQdt, C_art, Rp_art, Zc_art)
    residual = NaN(size(P_art));
    rmse = NaN;
    nrmse = NaN;

    if ~isfinite(C_art) || ~isfinite(Rp_art) || ~isfinite(Zc_art) || ...
            Rp_art <= 0 || Zc_art < 0
        return;
    end

    residual = P_art ./ Rp_art + C_art .* dPdt - ...
        (1 + Zc_art ./ Rp_art) .* Q_in - C_art .* Zc_art .* dQdt;
    rmse = sqrt(mean(residual .^ 2));
    nrmse = normalize_residual_rmse(rmse, Q_in);
end


function nrmse = normalize_residual_rmse(rmse, Q_in)
    nrmse = NaN;
    q_scale = sqrt(mean(Q_in .^ 2));
    if isfinite(rmse) && isfinite(q_scale) && q_scale > 1e-9
        nrmse = rmse / q_scale;
    end
end


function m = finite_mean(x)
    x = x(isfinite(x));
    if isempty(x)
        m = NaN;
    else
        m = mean(x);
    end
end


function s = finite_std(x)
    x = x(isfinite(x));
    if isempty(x)
        s = NaN;
    elseif numel(x) == 1
        s = 0;
    else
        s = std(x);
    end
end


%% ========================================================================
%  V4 Core Simulation Functions
%% ========================================================================

function f = cardiac_alg_v4(y, params)
% Algebraic constraint residual at t=0 (used by fsolve)
    B  = get_constants_v4(0, params);
    k  = params.k;
    Cd = params.Cd;
    f  = zeros(24, 1);

    f(1) = y(1) - 60;
    f(2) = y(2) - B(1) - B(2) * (y(1) - B(3));
    f(3) = y(3) - valve_flow_v4(y(2) - y(5),  Cd, k, params.valve_mi);

    f(4) = y(4) - 130;
    f(5) = y(5) - B(5) - B(6) * (y(4) - B(11));
    f(6) = y(6) - valve_flow_v4(y(5) - y(13), Cd, k, params.valve_ao);

    f(7) = y(7) - 39;
    f(8) = y(8) - B(9) - B(10) * (y(7) - B(11));
    f(9) = y(9) - valve_flow_v4(y(8) - y(11), Cd, k, params.valve_ti);

    f(10) = y(10) - 110;
    f(11) = y(11) - B(13) - B(14) * (y(10) - B(15));
    f(12) = y(12) - valve_flow_v4(y(11) - y(19), Cd, k, params.valve_po);

    f(13) = y(13) - 100;
    f(14) = y(14) - 0;
    f(15) = y(15) - 100;
    f(16) = y(16) - 0;
    f(17) = y(17) - 10;
    f(18) = y(18) - (y(17) - y(8)) / B(24);

    f(19) = y(19) - 20;
    f(20) = y(20) - 0;
    f(21) = y(21) - 20;
    f(22) = y(22) - 0;
    f(23) = y(23) - 10;
    f(24) = y(24) - (y(23) - y(2)) / B(32);
end


function f = cardiac_dae_v4(t, y, yp, params)
% DAE residual F(t,y,y')=0 (main equation for ode15i)
    B  = get_constants_v4(t, params);
    k  = params.k;
    Cd = params.Cd;
    f  = zeros(24, 1);

    f(1) = yp(1) - y(24) + y(3);
    f(2) = y(2) - B(1) - B(2) * (y(1) - B(3));
    f(3) = y(3) - valve_flow_v4(y(2) - y(5),  Cd, k, params.valve_mi);

    f(4) = yp(4) - y(3) + y(6);
    f(5) = y(5) - B(5) - B(6) * (y(4) - B(7));
    f(6) = y(6) - valve_flow_v4(y(5) - y(13), Cd, k, params.valve_ao);

    f(7) = yp(7) - y(18) + y(9);
    f(8) = y(8) - B(9) - B(10) * (y(7) - B(11));
    f(9) = y(9) - valve_flow_v4(y(8) - y(11), Cd, k, params.valve_ti);

    f(10) = yp(10) - y(9) + y(12);
    f(11) = y(11) - B(13) - B(14) * (y(10) - B(15));
    f(12) = y(12) - valve_flow_v4(y(11) - y(19), Cd, k, params.valve_po);

    f(13) = yp(13) - (y(6)  - y(14)) / B(17);
    f(14) = yp(14) - (y(13) - y(15) - B(18)*y(14)) / B(19);
    f(15) = yp(15) - (y(14) - y(16)) / B(20);
    f(16) = yp(16) - (y(15) - y(17) - B(21)*y(16)) / B(22);
    f(17) = yp(17) - (y(16) - y(18)) / B(23);
    f(18) = y(18)  - (y(17) - y(8))  / B(24);

    f(19) = yp(19) - (y(12) - y(20)) / B(25);
    f(20) = yp(20) - (y(19) - y(21) - B(26)*y(20)) / B(27);
    f(21) = yp(21) - (y(20) - y(22)) / B(28);
    f(22) = yp(22) - (y(21) - y(23) - B(29)*y(22)) / B(30);
    f(23) = yp(23) - (y(22) - y(24)) / B(31);
    f(24) = y(24)  - (y(23) - y(2))  / B(32);
end


function [Jy, Jyp] = cardiac_jacobians_v4(t, y, ~, params)
% Analytical Jacobians (df/dy and df/dyp) for ode15i
    B  = get_constants_v4(t, params);
    k  = params.k;
    Cd = params.Cd;
    Jy = zeros(24, 24);

    [~, dQ_mi] = valve_flow_v4(y(2)  - y(5),  Cd, k, params.valve_mi);
    [~, dQ_ao] = valve_flow_v4(y(5)  - y(13), Cd, k, params.valve_ao);
    [~, dQ_ti] = valve_flow_v4(y(8)  - y(11), Cd, k, params.valve_ti);
    [~, dQ_pa] = valve_flow_v4(y(11) - y(19), Cd, k, params.valve_po);

    Jy(1,24) = -1;       Jy(1,3)  =  1;
    Jy(2,1)  = -B(2);    Jy(2,2)  =  1;
    Jy(3,2)  = -dQ_mi;   Jy(3,5)  =  dQ_mi;  Jy(3,3)  = 1;

    Jy(4,3)  = -1;       Jy(4,6)  =  1;
    Jy(5,4)  = -B(6);    Jy(5,5)  =  1;
    Jy(6,5)  = -dQ_ao;   Jy(6,13) =  dQ_ao;  Jy(6,6)  = 1;

    Jy(7,9)  =  1;       Jy(7,18) = -1;
    Jy(8,7)  = -B(10);   Jy(8,8)  =  1;
    Jy(9,8)  = -dQ_ti;   Jy(9,11) =  dQ_ti;  Jy(9,9)  = 1;

    Jy(10,9)  = -1;      Jy(10,12) =  1;
    Jy(11,10) = -B(14);  Jy(11,11) =  1;
    Jy(12,11) = -dQ_pa;  Jy(12,19) =  dQ_pa; Jy(12,12) = 1;

    Jy(13,6)  = -1/B(17);  Jy(13,14) =  1/B(17);
    Jy(14,13) = -1/B(19);  Jy(14,14) =  B(18)/B(19);  Jy(14,15) = 1/B(19);
    Jy(15,14) = -1/B(20);  Jy(15,16) =  1/B(20);
    Jy(16,15) = -1/B(22);  Jy(16,16) =  B(21)/B(22);  Jy(16,17) = 1/B(22);
    Jy(17,16) = -1/B(23);  Jy(17,18) =  1/B(23);
    Jy(18,8)  =  1/B(24);  Jy(18,17) = -1/B(24);      Jy(18,18) = 1;

    Jy(19,12) = -1/B(25);  Jy(19,20) =  1/B(25);
    Jy(20,19) = -1/B(27);  Jy(20,20) =  B(26)/B(27);  Jy(20,21) = 1/B(27);
    Jy(21,20) = -1/B(28);  Jy(21,22) =  1/B(28);
    Jy(22,21) = -1/B(30);  Jy(22,22) =  B(29)/B(30);  Jy(22,23) = 1/B(30);
    Jy(23,22) = -1/B(31);  Jy(23,24) =  1/B(31);
    Jy(24,2)  =  1/B(32);  Jy(24,23) = -1/B(32);      Jy(24,24) = 1;

    Jyp = zeros(24, 24);
    diff_idx = [1, 4, 7, 10, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23];
    for i = diff_idx
        Jyp(i, i) = 1;
    end
end


function [Q, dQ_ddP] = valve_flow_v4(dP, Cd, k, valve_params)
% V4 unified valve flow model: LSE smooth abs + generalized logistic area
%   Q(dP) = Cd * A(dP) * dP / sqrt(LSE(dP))
    A_leak = valve_params(1);
    A_max  = valve_params(2);
    B_v    = valve_params(3);
    M_v    = valve_params(4);
    nu     = valve_params(5);

    % Numerically stable LSE: |dP| + (1/k)*log(1 + exp(-2k|dP|))
    abs_dP = abs(dP);
    LSE_dP = abs_dP + (1/k) * log(1 + exp(-2 * k * abs_dP));

    % Generalized logistic area function (exponent clamped to prevent overflow)
    z    = -B_v * (dP - M_v);
    z    = max(min(z, 700), -700);
    A_dP = A_leak + (A_max - A_leak) / ((1 + exp(z))^(1/nu));

    sqrt_LSE = sqrt(LSE_dP);
    Q = Cd * A_dP * (dP / sqrt_LSE);

    if nargout > 1
        if abs_dP < 1e-12
            dLSE_ddP = 0;
        else
            u_exp    = exp(-2 * k * abs_dP);
            sign_dP  = sign(dP);
            dLSE_ddP = sign_dP * (1 - u_exp) / (1 + u_exp);
        end

        dF1  = (sqrt_LSE - dP * dLSE_ddP / (2 * sqrt_LSE)) / LSE_dP;
        ez   = exp(z);
        base = 1 + ez;
        dAdz = (A_max - A_leak) * (-1/nu) * base^(-1/nu - 1) * ez;
        dzdP = -B_v;
        dF2  = dAdz * dzdP;

        dQ_ddP = Cd * (dF1 * A_dP + (dP / sqrt_LSE) * dF2);
    end
end


function B = get_constants_v4(t, params)
% Time-varying system constant vector B(1:32).
% B(4/8/12/16) are placeholders (valve params moved to valve_params struct).
    RR  = params.RR;
    Tac = params.Tac;
    Tme = params.Tme;
    Tce = params.Tce;

    Ela_max = params.Ela_max;  Ela_min = params.Ela_min;
    Elv_max = params.Elv_max;  Elv_min = params.Elv_min;
    Era_max = params.Era_max;  Era_min = params.Era_min;
    Erv_max = params.Erv_max;  Erv_min = params.Erv_min;

    scale_factor = params.scale_factor;

    tcar = mod(t, RR);

    if tcar <= Tac
        ea = 0;
    else
        ea = 1 - cos((tcar - Tac) * 2 * pi / (RR - Tac));
    end

    if tcar < Tme
        ev = 1 - cos(tcar * pi / Tme);
    elseif tcar < Tce
        ev = 1 + cos((tcar - Tme) * pi / (Tce - Tme));
    else
        ev = 0;
    end

    Rsat = params.Rsat_base * scale_factor;
    Rsar = params.Rsar_base * scale_factor;
    Rscp = params.Rscp_base * scale_factor;

    B = zeros(32, 1);

    % Left Atrium
    B(1) = 1;
    B(2) = Ela_min + 0.5 * (Ela_max - Ela_min) * ea;
    B(3) = 4;
    B(4) = 0;   % placeholder (CQ_mi in V3, now global Cd)

    % Left Ventricle
    B(5) = 1;
    B(6) = Elv_min + 0.5 * (Elv_max - Elv_min) * ev;
    B(7) = 5;
    B(8) = 0;   % placeholder (CQ_ao in V3)

    % Right Atrium
    B(9)  = 1;
    B(10) = Era_min + 0.5 * (Era_max - Era_min) * ea;
    B(11) = 4;
    B(12) = 0;  % placeholder (CQ_ti in V3)

    % Right Ventricle
    B(13) = 1;
    B(14) = Erv_min + 0.5 * (Erv_max - Erv_min) * ev;
    B(15) = 10;
    B(16) = 0;  % placeholder (CQ_po in V3)

    % Systemic Circulation
    B(17) = 0.08;
    B(18) = 0.003;
    B(19) = 0.000062;
    B(20) = 1.3;
    B(21) = Rsat + Rsar + Rscp;
    B(22) = 0.0017;
    B(23) = 20.5;
    B(24) = 0.075;

    % Pulmonary Circulation
    B(25) = 0.18;
    B(26) = 0.002;
    B(27) = 0.000052;
    B(28) = 3.8;
    B(29) = 0.13 * params.Rpulm_scale;
    B(30) = 0.0017;
    B(31) = 20.5;
    B(32) = 0.006;
end
