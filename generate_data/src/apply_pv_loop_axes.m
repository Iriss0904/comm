function apply_pv_loop_axes(ax, mode)
%APPLY_PV_LOOP_AXES Fixed axis limits for PV-loop plots (cross-patient comparison).
%
%   apply_pv_loop_axes(gca, 'lv')   % LV: V vs P_lv
%   apply_pv_loop_axes(gca, 'rv')   % RV: V vs P_rv
%   apply_pv_loop_axes(gca, 'both') % LV+RV on same axes (envelope limits)
%
% Limits are chosen to cover typical outputs from this repository's validation
% ranges (e.g. SV_lv up to 200 mL, SBP up to 150 mmHg) with margin for extremes.

if nargin < 2
    error('apply_pv_loop_axes: usage apply_pv_loop_axes(ax, ''lv''|''rv''|''both'')');
end
mode = lower(char(mode));
valid = {'lv', 'rv', 'both'};
if ~ismember(mode, valid)
    error('apply_pv_loop_axes: mode must be lv, rv, or both');
end

switch mode
    case 'lv'
        xlim(ax, [0, 320]);
        ylim(ax, [-10, 220]);
    case 'rv'
        xlim(ax, [0, 280]);
        ylim(ax, [-10, 120]);
    case 'both'
        xlim(ax, [0, 320]);
        ylim(ax, [-10, 220]);
end

end
