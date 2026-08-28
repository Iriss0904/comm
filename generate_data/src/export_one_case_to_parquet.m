function catalog_row = export_one_case_to_parquet(case_id, raw_k, summary_k, dataset_root)
% =========================================================================
% iceberg_pipeline_export_one_run
% =========================================================================
% Writes one case into:
%   dataset_root/timeseries/
%   dataset_root/metrics/
%   dataset_root/metadata/
%
% Returns one row for sim_runs_catalog.parquet
% =========================================================================


    %% ---------------- Create folders ----------------
    ts_dir = fullfile(dataset_root, "timeseries");
    mt_dir = fullfile(dataset_root, "metrics");
    md_dir = fullfile(dataset_root, "metadata");

    if ~exist(dataset_root, "dir"), mkdir(dataset_root); end
    if ~exist(ts_dir, "dir"), mkdir(ts_dir); end
    if ~exist(mt_dir, "dir"), mkdir(mt_dir); end
    if ~exist(md_dir, "dir"), mkdir(md_dir); end

    %% ---------------- Check full trajectory exists ----------------
    if ~isfield(raw_k, "t_full") || ~isfield(raw_k, "y_full")
        error("raw_k missing t_full/y_full. suit_data_ode_regurg must return full trajectory.");
    end

    t = raw_k.t_full(:);
    Y = raw_k.y_full;
    var_names = string(raw_k.var_names(:));

    if size(Y,1) ~= numel(t)
        error("y_full must be [N x M] with N=numel(t_full). Got %dx%d vs N=%d", ...
            size(Y,1), size(Y,2), numel(t));
    end

    %% ---------------- Extract 10-15 s window ----------------
    tmin = 10;
    tmax = 15;
    mask = (t >= tmin) & (t <= tmax);

    if ~any(mask)
        error("Empty 10-15s window for %s. t_full range=[%.3f, %.3f].", case_id, min(t), max(t));
    end

    t_win = t(mask);
    Y_win = Y(mask, :);

    %% ---------------- Build timeseries table ----------------
    safe_names = matlab.lang.makeValidName(var_names);
    Ts = array2table(Y_win, 'VariableNames', cellstr(safe_names));
    Ts.time = t_win;
    Ts = movevars(Ts, 'time', 'Before', 1);

    %% ---------------- Build metrics table ----------------
    metrics = struct2table(summary_k, "AsArray", true);
    metrics.case_id = string(case_id);
    metrics = movevars(metrics, "case_id", "Before", 1);

    %% ---------------- Build metadata table ----------------
    run_id = string(char(java.util.UUID.randomUUID()));

    md = table();
    md.run_id = run_id;
    md.case_id = string(case_id);
    md.created_at = string(datetime("now","Format","yyyy-MM-dd HH:mm:ss"));
    md.window_start = 10;
    md.window_end = 15;
    md.qc_pass = true;

    % save key input params explicitly
    add_if_exists("param_Elv_max");
    add_if_exists("param_scale_factor");
    add_if_exists("param_HR");
    add_if_exists("param_leak_mi");
    add_if_exists("param_leak_ao");
    add_if_exists("param_leak_ti");
    add_if_exists("param_leak_po");
    add_if_exists("param_Erv_max");
    add_if_exists("param_Rpulm_scale");
    add_if_exists("param_CQmi");
    add_if_exists("param_CQao");
    add_if_exists("param_CQtri");
    add_if_exists("param_CQpo");

    %% ---------------- Output paths ----------------
    out_timeseries = fullfile(ts_dir, case_id + "_timeseries.parquet");
    out_metrics    = fullfile(mt_dir, case_id + "_metrics.parquet");
    out_metadata   = fullfile(md_dir, case_id + "_metadata.parquet");

    %% ---------------- Write files ----------------
    parquetwrite(out_timeseries, Ts);
    parquetwrite(out_metrics, metrics);
    parquetwrite(out_metadata, md);

    %% ---------------- Return one catalog row ----------------
    catalog_row = table( ...
        run_id, ...
        string(case_id), ...
        true, ...
        string(out_timeseries), ...
        string(out_metrics), ...
        string(out_metadata), ...
        md.created_at, ...
        'VariableNames', {'run_id','case_id','qc_pass','timeseries_ref','metrics_ref','metadata_ref','created_at'} ...
    );

    %% ---------------- local helper ----------------
    function add_if_exists(field_name)
        if isfield(summary_k, field_name)
            md.(field_name) = summary_k.(field_name);
        end
    end
end