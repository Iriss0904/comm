function run_batch_from_table_v4(config_path)
%RUN_BATCH_FROM_TABLE_V4 Config-driven, resumable V4 batch runner.
%   This function is intentionally separate from batch_run_clinical_v4.m so
%   registered simulator requests can be executed without editing the legacy
%   interactive batch script.  Each input-table row retains its global
%   request_row_id; completed rows are appended to a durable checkpoint before
%   the next simulation starts.

    if nargin ~= 1 || ~(ischar(config_path) || isstring(config_path))
        error('Usage: run_batch_from_table_v4(config_path)');
    end
    script_dir = fileparts(mfilename('fullpath'));
    addpath(genpath(fullfile(script_dir, 'src')));
    config_path = resolve_path(char(config_path), script_dir);
    if ~exist(config_path, 'file')
        error('Config file not found: %s', config_path);
    end
    cfg = jsondecode(fileread(config_path));
    cfg = validate_config(cfg, script_dir);

    param_names = {'Elv_max','Erv_max','scale_factor','Rpulm_scale','HR', ...
        'leak_mi','leak_ao','leak_ti','leak_po','CQmi','CQao','CQtri','CQpo'};
    T_input = readtable(cfg.input_param_table_path, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    missing = param_names(~ismember(param_names, T_input.Properties.VariableNames));
    if ~isempty(missing)
        error('Input table is missing required parameter columns: %s', strjoin(missing, ', '));
    end
    if isempty(T_input) || any(~isfinite(T_input{:, param_names}), 'all')
        error('Input table must contain at least one finite value for every required parameter.');
    end

    total_rows = height(T_input);
    row_start = cfg.row_start;
    row_end = min(cfg.row_end, total_rows);
    if row_start > row_end
        error('Requested row range [%d, %d] is outside input table with %d rows.', row_start, cfg.row_end, total_rows);
    end
    if cfg.max_rows > 0
        row_end = min(row_end, row_start + cfg.max_rows - 1);
    end
    request_ids = (row_start:row_end)';

    assert_simulator_dependencies();
    prepare_output_root(cfg, config_path, total_rows, row_start, row_end);
    status_path = fullfile(cfg.output_dir, 'request_status.csv');
    catalog_path = fullfile(cfg.output_dir, 'case_catalog.csv');
    log_path = fullfile(cfg.output_dir, 'run.log');
    append_line(log_path, sprintf('%s START run_id=%s rows=%d:%d', now_utc(), cfg.run_id, row_start, row_end));
    completed = completed_rows(status_path);

    success_count = 0;
    failure_count = 0;
    run_timer = tic;
    for ii = 1:numel(request_ids)
        request_row_id = request_ids(ii);
        case_number = cfg.case_id_offset + request_row_id;
        case_id = sprintf('case_%06d', case_number);
        if isKey(completed, request_row_id)
            append_line(log_path, sprintf('%s SKIP request_row_id=%d prior_status=%s', ...
                now_utc(), request_row_id, completed(request_row_id)));
            continue;
        end

        row = T_input(request_row_id, :);
        values = row{1, param_names};
        if cfg.round_hr_from_table
            values(5) = round(values(5));
        end
        started_at = now_utc();
        try
            [summary_k, raw_k] = suit_data_ode_v4(values(1), values(3), ...
                'HR', values(5), 'Erv_max', values(2), 'Rpulm_scale', values(4), ...
                'leak_mi', values(6), 'leak_ao', values(7), 'leak_ti', values(8), ...
                'leak_po', values(9), 'CQmi', values(10), 'CQao', values(11), ...
                'CQtri', values(12), 'CQpo', values(13), 't_total', cfg.t_total, ...
                'n_points', cfg.n_points, 'n_last_cycles', 3, 'verbose', false);
            if ~summary_is_finite(summary_k)
                error('Simulator returned non-finite scalar summary values.');
            end
            if cfg.write_timeseries
                export_one_case_to_parquet(case_id, raw_k, summary_k, cfg.output_dir);
            else
                export_summary_and_metadata(case_id, summary_k, cfg.output_dir);
            end
            append_catalog(catalog_path, request_row_id, case_id, cfg.output_dir, cfg.write_timeseries);
            append_status(status_path, request_row_id, case_id, 'success', started_at, now_utc(), '', values);
            append_line(log_path, sprintf('%s SUCCESS request_row_id=%d case_id=%s solve_seconds=%.3f', ...
                now_utc(), request_row_id, case_id, raw_k.solve_time));
            success_count = success_count + 1;
        catch ME
            append_status(status_path, request_row_id, case_id, 'solver_failure', started_at, now_utc(), ME.message, values);
            append_line(log_path, sprintf('%s FAILURE request_row_id=%d case_id=%s error=%s', ...
                now_utc(), request_row_id, case_id, sanitise(ME.message)));
            failure_count = failure_count + 1;
        end
    end

    manifest_path = fullfile(cfg.output_dir, 'run_manifest.json');
    manifest = jsondecode(fileread(manifest_path));
    manifest.completed_at_utc = now_utc();
    manifest.elapsed_seconds_this_invocation = toc(run_timer);
    manifest.successes_this_invocation = success_count;
    manifest.failures_this_invocation = failure_count;
    manifest.status = 'completed_or_checkpointed';
    write_json(manifest_path, manifest);
    append_line(log_path, sprintf('%s END successes=%d failures=%d elapsed_seconds=%.3f', ...
        now_utc(), success_count, failure_count, toc(run_timer)));
end

function cfg = validate_config(cfg, script_dir)
    required = {'sampling_mode','input_param_table_path','output_dir','run_id','t_total','n_points', ...
        'enable_output_validation','round_hr_from_table','write_timeseries'};
    for i = 1:numel(required)
        if ~isfield(cfg, required{i})
            error('Config is missing required field: %s', required{i});
        end
    end
    if ~strcmp(char(cfg.sampling_mode), 'from_table')
        error('This runner only accepts sampling_mode="from_table".');
    end
    if logical(cfg.enable_output_validation)
        error('This runner is for sealed raw simulator output: enable_output_validation must be false.');
    end
    cfg.input_param_table_path = resolve_path(char(cfg.input_param_table_path), script_dir);
    cfg.output_dir = resolve_path(char(cfg.output_dir), script_dir);
    if ~exist(cfg.input_param_table_path, 'file')
        error('Input parameter table does not exist: %s', cfg.input_param_table_path);
    end
    if ~isfield(cfg, 'row_start'), cfg.row_start = 1; end
    if ~isfield(cfg, 'row_end'), cfg.row_end = inf; end
    if ~isfield(cfg, 'max_rows'), cfg.max_rows = 0; end
    if ~isfield(cfg, 'case_id_offset'), cfg.case_id_offset = 0; end
    if ~isfield(cfg, 'resume'), cfg.resume = false; end
    cfg.row_start = double(cfg.row_start);
    cfg.row_end = double(cfg.row_end);
    cfg.max_rows = double(cfg.max_rows);
    cfg.case_id_offset = double(cfg.case_id_offset);
    if cfg.row_start < 1 || mod(cfg.row_start, 1) ~= 0 || cfg.max_rows < 0
        error('row_start must be a positive integer and max_rows must be non-negative.');
    end
end

function prepare_output_root(cfg, config_path, total_rows, row_start, row_end)
    manifest_path = fullfile(cfg.output_dir, 'run_manifest.json');
    if exist(cfg.output_dir, 'dir')
        files = dir(cfg.output_dir);
        non_dot = files(~ismember({files.name}, {'.','..'}));
        if ~isempty(non_dot) && ~cfg.resume
            error('Refusing non-empty output directory without resume=true: %s', cfg.output_dir);
        end
        if cfg.resume && ~exist(manifest_path, 'file')
            error('resume=true requires an existing run_manifest.json in %s', cfg.output_dir);
        end
    else
        mkdir(cfg.output_dir);
    end
    if exist(manifest_path, 'file')
        existing = jsondecode(fileread(manifest_path));
        if ~strcmp(existing.input_parameter_table_sha256, sha256_file(cfg.input_param_table_path)) || ...
                ~strcmp(existing.run_id, cfg.run_id)
            error('Resume manifest does not match run_id or frozen input parameter-table hash.');
        end
        return;
    end
    manifest = struct();
    manifest.status = 'running';
    manifest.run_id = cfg.run_id;
    manifest.started_at_utc = now_utc();
    manifest.config_path = config_path;
    manifest.config_sha256 = sha256_file(config_path);
    manifest.input_parameter_table_path = cfg.input_param_table_path;
    manifest.input_parameter_table_sha256 = sha256_file(cfg.input_param_table_path);
    manifest.input_rows_total = total_rows;
    manifest.request_row_start = row_start;
    manifest.request_row_end = row_end;
    manifest.matlab_version = version;
    manifest.matlab_release = version('-release');
    runner_path = which('run_batch_from_table_v4');
    manifest.runner_sha256 = sha256_file(runner_path);
    manifest.model_source_sha256 = sha256_file(fullfile(fileparts(runner_path), 'src', 'suit_data_ode_v4.m'));
    manifest.export_source_sha256 = sha256_file(fullfile(fileparts(runner_path), 'src', 'export_one_case_to_parquet.m'));
    manifest.settings = cfg;
    write_json(manifest_path, manifest);
end

function completed = completed_rows(status_path)
    completed = containers.Map('KeyType', 'double', 'ValueType', 'char');
    if ~exist(status_path, 'file'), return; end
    T = readtable(status_path, 'Delimiter', ',', 'TextType', 'string', 'VariableNamingRule', 'preserve');
    for i = 1:height(T)
        completed(T.request_row_id(i)) = char(T.status(i));
    end
end

function append_status(path, request_row_id, case_id, status, started_at, finished_at, err, values)
    header = 'request_row_id,case_id,status,started_at_utc,finished_at_utc,error,Elv_max,Erv_max,scale_factor,Rpulm_scale,HR,leak_mi,leak_ao,leak_ti,leak_po,CQmi,CQao,CQtri,CQpo';
    fid = open_append(path, header);
    fprintf(fid, '%d,%s,%s,%s,%s,%s', request_row_id, case_id, status, started_at, finished_at, sanitise(err));
    fprintf(fid, ',%.17g', values);
    fprintf(fid, '\n'); fclose(fid);
end

function append_catalog(path, request_row_id, case_id, output_dir, has_timeseries)
    header = 'request_row_id,case_id,timeseries_ref,metrics_ref,metadata_ref';
    fid = open_append(path, header);
    if has_timeseries
        ts_ref = fullfile(output_dir, 'timeseries', [case_id '_timeseries.parquet']);
    else
        ts_ref = '';
    end
    mt_ref = fullfile(output_dir, 'metrics', [case_id '_metrics.parquet']);
    md_ref = fullfile(output_dir, 'metadata', [case_id '_metadata.parquet']);
    fprintf(fid, '%d,%s,%s,%s,%s\n', request_row_id, case_id, ts_ref, mt_ref, md_ref); fclose(fid);
end

function export_summary_and_metadata(case_id, summary_k, output_dir)
    mt_dir = fullfile(output_dir, 'metrics'); md_dir = fullfile(output_dir, 'metadata');
    if ~exist(mt_dir, 'dir'), mkdir(mt_dir); end
    if ~exist(md_dir, 'dir'), mkdir(md_dir); end
    metrics = struct2table(summary_k, 'AsArray', true); metrics.case_id = string(case_id);
    metrics = movevars(metrics, 'case_id', 'Before', 1);
    parquetwrite(fullfile(mt_dir, [case_id '_metrics.parquet']), metrics);
    md = table(string(case_id), string(now_utc()), 'VariableNames', {'case_id','created_at_utc'});
    parquetwrite(fullfile(md_dir, [case_id '_metadata.parquet']), md);
end

function tf = summary_is_finite(summary_k)
    tf = true; names = fieldnames(summary_k);
    for i = 1:numel(names)
        value = summary_k.(names{i});
        if isnumeric(value) && isscalar(value) && ~isfinite(value)
            tf = false; return;
        end
    end
end

function fid = open_append(path, header)
    needs_header = ~exist(path, 'file') || dir(path).bytes == 0;
    fid = fopen(path, 'a');
    if fid < 0, error('Cannot open checkpoint file: %s', path); end
    if needs_header, fprintf(fid, '%s\n', header); end
end

function append_line(path, line)
    fid = fopen(path, 'a'); if fid < 0, error('Cannot write log: %s', path); end
    fprintf(fid, '%s\n', line); fclose(fid);
end

function value = sanitise(value)
    value = strrep(char(value), ',', ';'); value = strrep(value, sprintf('\n'), ' '); value = strrep(value, sprintf('\r'), ' ');
end

function p = resolve_path(p, base_dir)
    if isempty(p), error('Path value must not be empty.'); end
    if ispc && startsWith(p, '\\'), return; end
    if startsWith(p, '/') || (~isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once')))
        return;
    end
    p = fullfile(base_dir, p);
end

function value = sha256_file(path)
    % Windows MATLAB supports .NET byte arrays directly.  Do not use a
    % MATLAB int8 buffer with java.io.FileInputStream.read: MATLAB passes
    % that buffer by value, yielding a hash of zero bytes instead of file data.
    bytes_in = System.IO.File.ReadAllBytes(path);
    sha = System.Security.Cryptography.SHA256Managed;
    bytes = uint8(sha.ComputeHash(bytes_in));
    value = lower(reshape(dec2hex(bytes, 2).', 1, []));
end

function assert_simulator_dependencies()
    missing = {};
    for fn = {'fsolve', 'optimoptions', 'decic', 'ode15i', 'parquetwrite'}
        if exist(fn{1}, 'file') ~= 2
            missing{end+1} = fn{1}; %#ok<AGROW>
        end
    end
    if ~isempty(missing)
        error(['MATLAB simulator prerequisites are unavailable: %s. ', ...
            'Install/repair Optimization Toolbox before starting a new run; ', ...
            'no request rows were simulated.'], strjoin(missing, ', '));
    end
end

function write_json(path, data)
    fid = fopen(path, 'w'); if fid < 0, error('Cannot write manifest: %s', path); end
    fwrite(fid, jsonencode(data, 'PrettyPrint', true), 'char'); fclose(fid);
end

function value = now_utc()
    value = char(datetime('now', 'TimeZone', 'UTC', 'Format', "yyyy-MM-dd'T'HH:mm:ss'Z'"));
end
