function result = validate_table_batch_vs_standard_v4(batch_dir, case_row_idx, output_dir)
%VALIDATE_TABLE_BATCH_VS_STANDARD_V4 Numerically rerun one table-batch case.
%   Unlike the legacy validation script, this entry accepts a config-runner
%   batch directory and catalog row.  It compares exported scalar metrics and
%   the 10--15 s waveform window against a fresh deterministic V4 simulation.

    if nargin < 2
        error('Usage: validate_table_batch_vs_standard_v4(batch_dir, case_row_idx, output_dir)');
    end
    if nargin < 3 || isempty(output_dir)
        output_dir = fullfile(batch_dir, sprintf('validation_case_%06d', case_row_idx));
    end
    script_dir = fileparts(mfilename('fullpath'));
    addpath(genpath(fullfile(fileparts(script_dir), 'src')));
    if exist(output_dir, 'dir')
        entries = dir(output_dir);
        if any(~ismember({entries.name}, {'.', '..'}))
            error('Refusing to overwrite non-empty validation directory: %s', output_dir);
        end
    else
        mkdir(output_dir);
    end

    catalog_path = fullfile(batch_dir, 'case_catalog.csv');
    status_path = fullfile(batch_dir, 'request_status.csv');
    if ~exist(catalog_path, 'file') || ~exist(status_path, 'file')
        error('Expected config-runner case_catalog.csv and request_status.csv in %s', batch_dir);
    end
    catalog = readtable(catalog_path, 'Delimiter', ',', 'TextType', 'string', 'VariableNamingRule', 'preserve');
    status = readtable(status_path, 'Delimiter', ',', 'TextType', 'string', 'VariableNamingRule', 'preserve');
    if case_row_idx < 1 || case_row_idx > height(catalog) || mod(case_row_idx, 1) ~= 0
        error('case_row_idx must be an integer in [1, %d].', height(catalog));
    end
    entry = catalog(case_row_idx, :);
    status_row = status(status.request_row_id == entry.request_row_id, :);
    if height(status_row) ~= 1 || status_row.status ~= "success"
        error('Catalog request_row_id=%d does not map to exactly one successful status row.', entry.request_row_id);
    end
    if ~isfile(entry.metrics_ref) || ~isfile(entry.timeseries_ref)
        error('Missing batch output for request_row_id=%d.', entry.request_row_id);
    end
    batch_metrics = parquetread(entry.metrics_ref);
    batch_waveforms = parquetread(entry.timeseries_ref);

    [summary, raw] = suit_data_ode_v4( ...
        status_row.Elv_max, status_row.scale_factor, ...
        'HR', status_row.HR, 'Erv_max', status_row.Erv_max, ...
        'Rpulm_scale', status_row.Rpulm_scale, 'leak_mi', status_row.leak_mi, ...
        'leak_ao', status_row.leak_ao, 'leak_ti', status_row.leak_ti, ...
        'leak_po', status_row.leak_po, 'CQmi', status_row.CQmi, ...
        'CQao', status_row.CQao, 'CQtri', status_row.CQtri, 'CQpo', status_row.CQpo, ...
        't_total', 15, 'n_points', 15000, 'n_last_cycles', 3, 'verbose', false);

    metric_names = {'SBP','DBP','MAP','PP','sPAP','dPAP','mPAP','EDV_lv','ESV_lv', ...
        'SV_lv','EF_lv','LVSP','LVEDP','EDV_rv','ESV_rv','SV_rv','EF_rv','RVSP', ...
        'RVDP','CO','CO_rv','RAP','LAP','PCWP','SVR','PVR','SVR_dyn','PVR_dyn'};
    metric_names = metric_names(ismember(metric_names, batch_metrics.Properties.VariableNames));
    n_metrics = numel(metric_names);
    batch_values = zeros(n_metrics, 1); fresh_values = zeros(n_metrics, 1);
    for i = 1:n_metrics
        batch_values(i) = batch_metrics.(metric_names{i})(1);
        fresh_values(i) = summary.(metric_names{i});
    end
    metric_abs_error = abs(fresh_values - batch_values);
    metric_rel_error = metric_abs_error ./ max(abs(batch_values), eps);
    metrics_table = table(string(metric_names(:)), batch_values, fresh_values, ...
        fresh_values - batch_values, metric_abs_error, metric_rel_error, ...
        'VariableNames', {'metric','batch_value','fresh_value','difference','absolute_error','relative_error'});
    writetable(metrics_table, fullfile(output_dir, 'metric_comparison.csv'));

    waveform_names = setdiff(batch_waveforms.Properties.VariableNames, {'time'}, 'stable');
    waveform_abs_error = zeros(numel(waveform_names), 1);
    waveform_rmse = zeros(numel(waveform_names), 1);
    for i = 1:numel(waveform_names)
        idx = find(strcmp(raw.var_names, waveform_names{i}), 1);
        if isempty(idx)
            error('Exported waveform %s has no matching raw V4 state.', waveform_names{i});
        end
        expected = interp1(raw.t_full, raw.y_full(:, idx), batch_waveforms.time, 'linear');
        observed = batch_waveforms.(waveform_names{i});
        err = expected - observed;
        waveform_abs_error(i) = max(abs(err));
        waveform_rmse(i) = sqrt(mean(err.^2));
    end
    waveform_table = table(string(waveform_names(:)), waveform_abs_error, waveform_rmse, ...
        'VariableNames', {'waveform','max_absolute_error','rmse'});
    writetable(waveform_table, fullfile(output_dir, 'waveform_comparison.csv'));

    tolerance = struct('metric_max_absolute', 1e-8, 'waveform_max_absolute', 1e-8);
    result = struct();
    result.request_row_id = entry.request_row_id;
    result.case_id = char(entry.case_id);
    result.batch_dir = char(batch_dir);
    result.metric_count = n_metrics;
    result.waveform_count = numel(waveform_names);
    result.max_metric_absolute_error = max(metric_abs_error);
    result.max_metric_relative_error = max(metric_rel_error);
    result.max_waveform_absolute_error = max(waveform_abs_error);
    result.max_waveform_rmse = max(waveform_rmse);
    result.tolerance = tolerance;
    result.passed = result.max_metric_absolute_error <= tolerance.metric_max_absolute && ...
        result.max_waveform_absolute_error <= tolerance.waveform_max_absolute;
    result.fresh_solve_seconds = raw.solve_time;
    result.generated_at_utc = char(datetime('now', 'TimeZone', 'UTC', 'Format', "yyyy-MM-dd'T'HH:mm:ss'Z'"));
    fid = fopen(fullfile(output_dir, 'validation_report.json'), 'w');
    if fid < 0, error('Cannot write validation report.'); end
    fwrite(fid, jsonencode(result, 'PrettyPrint', true), 'char'); fclose(fid);
    if ~result.passed
        error('Deterministic validation failed for request_row_id=%d.', entry.request_row_id);
    end
end
