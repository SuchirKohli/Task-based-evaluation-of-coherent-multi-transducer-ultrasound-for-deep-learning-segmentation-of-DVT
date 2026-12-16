function generate_dataset(sample_ids, opts)
%GENERATE_DATASET  Simulate the samples listed in dataset/manifest.csv.
%   generate_dataset()                  all samples, in order, k-Wave on this machine
%   generate_dataset(1:9)               only these sample_ids
%   generate_dataset([], struct('worker', 2, 'n_workers', 3))
%                                       every 3rd sample starting at #2 (split work across machines)
%
% Colab GPU route (opts.mode):
%   'local'  (default) run k-Wave here (opts.kwave_engine 'cpp' or 'matlab'), beamform, save
%   'export' write each sample's k-Wave inputs to opts.export_dir (seconds per sample);
%            upload that folder and run colab/kwave_colab_worker.py on it
%   'import' beamform the worker's opts.rf_dir/sample_XXXX_rf.h5 files and save samples
% Export and import MUST use the same opts (ppw, steer_deg, kwave_t_offset).
%
% Grid and timing: opts.ppw (default 4). The echo-timing offset is taken from the
% point-target calibration for that ppw (colab/import_validation_set.m,
% 2026-12-06): 4 -> -190 ns, 5 -> -210 ns, 6 -> -180 ns. Any other ppw needs
% opts.kwave_t_offset set explicitly after calibrating it.
%
% Safe to stop and restart at any time:
%   - a finished sample is a complete dataset/samples/sample_XXXX.mat and is skipped;
%   - a sample is written to *.part first and renamed only when complete;
%   - reference runs are cached (output/ref_cache locally, refcache/ on Colab).
% Progress and errors go to dataset/generation_log.txt; an error in one sample
% is logged and the batch moves on.

here = fileparts(mfilename('fullpath'));
code_dir = fileparts(here);
root = fileparts(code_dir);
addpath(code_dir);
if nargin < 2, opts = struct(); end
d = struct( ...
    'mode', 'local', ...
    'manifest', fullfile(root, 'dataset', 'manifest.csv'), ...
    'out_dir', fullfile(root, 'dataset', 'samples'), ...
    'export_dir', fullfile(root, 'dataset', 'colab_export'), ...
    'rf_dir', fullfile(root, 'dataset', 'colab_rf'), ...
    'steer_deg', linspace(-12, 12, 5), ...
    'ppw', 4, ...
    'kwave_t_offset', [], ...       % [] = calibrated value for opts.ppw (table below)
    'snr_db', Inf, ...              % import: electronic noise added to the channel data before beamforming
    'kwave_engine', 'cpp', ...      % local mode: compiled k-Wave, ~105 s/run vs ~270 s in MATLAB
    'worker', 1, 'n_workers', 1);
fn = fieldnames(d);
for k = 1:numel(fn)
    if ~isfield(opts, fn{k}), opts.(fn{k}) = d.(fn{k}); end
end
if isempty(opts.kwave_t_offset)
    cal = containers.Map({4, 5, 6}, {-190e-9, -210e-9, -180e-9});
    assert(isKey(cal, opts.ppw), 'No timing calibration for ppw = %g: set opts.kwave_t_offset', opts.ppw);
    opts.kwave_t_offset = cal(opts.ppw);
end
if ~exist(opts.out_dir, 'dir'), mkdir(opts.out_dir); end

T = readtable(opts.manifest, 'TextType', 'char');
if nargin < 1 || isempty(sample_ids), sample_ids = T.sample_id.'; end
sample_ids = sample_ids(mod(sample_ids - opts.worker, opts.n_workers) == 0);
log_file = fullfile(root, 'dataset', 'generation_log.txt');

n_done = 0; t_all = tic;
for sid = sample_ids
    out_file = fullfile(opts.out_dir, sprintf('sample_%04d.mat', sid));
    rf_file  = fullfile(opts.rf_dir, sprintf('sample_%04d_rf.h5', sid));
    switch opts.mode
        case 'local',  if exist(out_file, 'file'), continue; end
        case 'export', if exist(fullfile(opts.export_dir, 'samples', sprintf('sample_%04d.mat', sid)), 'file'), continue; end
        case 'import', if exist(out_file, 'file') || ~exist(rf_file, 'file'), continue; end
        otherwise, error('Unknown mode "%s"', opts.mode);
    end
    row = T(T.sample_id == sid, :);
    cfg = struct( ...
        'tag', 'ds', 'steer_deg', opts.steer_deg, 'make_figure', false, 'out_file', out_file, ...
        'ppw', opts.ppw, 'kwave_t_offset', opts.kwave_t_offset, ...
        'probe_y', row.probe_y_mm * 1e-3, 'probe_tilt_deg', row.tilt_deg, ...
        'fat_thickness', row.fat_mm * 1e-3, ...
        'art',  [row.art_y_mm  row.art_z_mm  row.art_r_mm]  * 1e-3, ...
        'vein', [row.vein_y_mm row.vein_z_mm row.vein_r_mm] * 1e-3, ...
        'clot_frac', row.clot_frac, 'clot_dir_deg', row.clot_dir_deg, 'clot_rim', 0, ...
        'clot_speckle', row.clot_speckle, 'seed', row.seed, 'kwave_engine', opts.kwave_engine, ...
        'snr_db', opts.snr_db);
    if strcmp(opts.mode, 'export'), cfg.colab_export = opts.export_dir; end
    if strcmp(opts.mode, 'import'), cfg.colab_import = rf_file; end
    t1 = tic;
    try
        txt = run_sim_isolated(cfg);
        hits = regexp(txt, 'reference cache hits (\d)/2', 'tokens');
        log_line = sprintf('ref hits %d/%d', sum(cellfun(@(c) str2double(c{1}), hits)), 2 * numel(hits));
        n_done = n_done + 1;
        msg = sprintf('%s  [%s] sample %04d (phantom %03d, pose %d, %s)  OK  %.1f min  %s', ...
            datestr(now, 'yyyy-mm-dd HH:MM'), opts.mode, sid, row.phantom_id, row.pose_id, ...
            row.clot_type{1}, toc(t1)/60, log_line); %#ok<TNOW1,DATST>
    catch err
        msg = sprintf('%s  [%s] sample %04d  ERROR  %s', datestr(now, 'yyyy-mm-dd HH:MM'), ...
            opts.mode, sid, strrep(err.message, newline, ' ')); %#ok<TNOW1,DATST>
    end
    if ~strcmp(opts.mode, 'export')
        fid = fopen(log_file, 'a'); fprintf(fid, '%s\n', msg); fclose(fid);
    end
    fprintf('%s\n', msg);
end
fprintf('Batch finished (%s): %d samples in %.1f min\n', opts.mode, n_done, toc(t_all)/60);
end
