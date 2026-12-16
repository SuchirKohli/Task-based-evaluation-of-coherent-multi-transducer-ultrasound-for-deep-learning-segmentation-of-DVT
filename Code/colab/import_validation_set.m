%% Import and check the Colab validation runs (see validation_cases.m)
% Put the worker's output files (*_rf.h5) in output/colab_validation/rf/ and run.
%   1. points_ppwN: position error, -6 dB widths and timing calibration per grid;
%                   points_ppw4 also compared channel-for-channel with MATLAB
%   2. dvt_ppw4   : channel data and images vs the MATLAB sample001 run
%   3. dvt_ppw5/6 : beamformed with their own calibrated timing; contrast stats
% Writes output/colab_validation/validation_summary.txt and compare_ppw.png
here = fileparts(mfilename('fullpath')); code_dir = fileparts(here); root = fileparts(code_dir);
addpath(code_dir, here, fullfile(code_dir, 'diagnostics'));
V = validation_cases();
val_dir = fileparts(V(1).cfg.out_file);
rf_dir  = fullfile(val_dir, 'rf');
fid = fopen(fullfile(val_dir, 'validation_summary.txt'), 'w');
cleanup = onCleanup(@() fclose(fid));
names  = {V.name};
cfg_of = @(n) V(strcmp(names, n)).cfg;
rf_of  = @(n) fullfile(rf_dir, [n '_rf.h5']);

% ---- 0. GPU time per k-Wave run --------------------------------------------
say(fid, '== GPU time per k-Wave run (phantom and reference runs, from the worker) ==');
for k = 1:numel(V)
    f = rf_of(V(k).name);
    sz = h5info(f, '/rf_data').Dataspace.Size;            % MATLAB order: [128 Nt 2 angles]
    n_runs = 2 * 2 * sz(end);                             % angles x probes x (phantom + reference)
    say(fid, '%-12s Nt %5d  %5.1f s per run  (%s)', V(k).name, sz(2), ...
        h5readatt(f, '/', 'seconds') / n_runs, h5readatt(f, '/', 'engine'));
end

% ---- 1. point targets: timing calibration and resolution per grid --------
say(fid, '\n== Point targets ==');
t_off = containers.Map('KeyType', 'double', 'ValueType', 'double');
for ppw = [4 5 6]
    n = sprintf('points_ppw%d', ppw);
    c = cfg_of(n); c.colab_import = rf_of(n); c.make_figure = false;
    run_sim_isolated(c);
    txt = run_diag(c.out_file);
    tok = regexp(txt, 'RECOMMENDED cfg.kwave_t_offset = (-?\d+)e-9', 'tokens', 'once');
    t_off(ppw) = str2double(tok{1}) * 1e-9;
    say(fid, '-- %s: recommended kwave_t_offset = %+.0f ns', n, t_off(ppw) * 1e9);
    rows = regexp(txt, '(T1R1|CoMTUS)\s+\([^\n]*', 'match');
    say(fid, '   path   point(z,y)    dz(mm)   dy(mm)   FWHMax  FWHMlat');
    for r = 1:numel(rows), say(fid, '   %s', rows{r}); end
end
M = load(fullfile(root, 'output', 'psf_points_v5diag.mat'), 'rf_data');
C = load(cfg_of('points_ppw4').out_file, 'rf_data');
[e, r] = rel_err(C.rf_data, M.rf_data);
say(fid, '-- points_ppw4 vs MATLAB run (psf_points_v5diag.mat): relative error %.2e, correlation %.6f', e, r);

% ---- 2. sample001 at 4 PPW: Colab vs MATLAB -------------------------------
say(fid, '\n== sample001 (DVT, 5 angles) ==');
c = cfg_of('dvt_ppw4'); c.colab_import = rf_of('dvt_ppw4'); c.make_figure = true;
run_sim_isolated(c);
M = load(fullfile(root, 'output', 'comtus_dvt_sample001_v5.mat'));
C = load(c.out_file);
[e, r] = rel_err(C.rf_data, M.rf_data);
say(fid, 'channel data vs MATLAB: relative error %.2e, correlation %.6f', e, r);
d = abs(C.b_comtus - M.b_comtus); vis = M.b_comtus > -40;
say(fid, 'CoMTUS B-mode vs MATLAB: max |difference| %.3f dB, median %.4f dB (pixels above -40 dB)', ...
    max(d(vis)), median(d(vis)));
say(fid, '%-22s %9s %9s %14s', 'image', 'CNR art', 'CNR vein', 'clot-patent dB');
report_stats(fid, 'MATLAB  ppw4', M);
report_stats(fid, 'Colab   ppw4', C);

% ---- 3. finer grids, each with its own timing calibration ----------------
P = {M, C};
lab = {'MATLAB, 4 PPW', 'Colab, 4 PPW'};
for ppw = [5 6]
    n = sprintf('dvt_ppw%d', ppw);
    c = cfg_of(n); c.colab_import = rf_of(n); c.make_figure = true;
    c.kwave_t_offset = t_off(ppw);
    run_sim_isolated(c);
    S = load(c.out_file);
    report_stats(fid, sprintf('Colab   ppw%d', ppw), S);
    P{end+1} = S; lab{end+1} = sprintf('Colab, %d PPW', ppw); %#ok<SAGROW>
end
fig = figure('Color', 'w', 'Position', [40 40 1500 380]);
for k = 1:numel(P)
    subplot(1, numel(P), k);
    imagesc(P{k}.y_img_vec*1e3, P{k}.z_img_vec*1e3, P{k}.b_comtus, [-45 0]);
    axis image; colormap gray; title(['CoMTUS DAS: ' lab{k}]); xlabel('y (mm)'); ylabel('z (mm)');
end
exportgraphics(fig, fullfile(val_dir, 'compare_ppw.png'), 'Resolution', 130);
say(fid, '\nFigures: %s, and dvt_ppw*.png in the same folder', fullfile(val_dir, 'compare_ppw.png'));

% =========================================================================
function say(fid, varargin)
s = sprintf(varargin{:});
fprintf('%s\n', s); fprintf(fid, '%s\n', s);
end

function [e, r] = rel_err(a, b)
n = min(size(a, 2), size(b, 2));                      % same Nt expected; guard anyway
a = double(a(:, 1:n, :, :)); b = double(b(:, 1:n, :, :));
e = norm(a(:) - b(:)) / norm(b(:));
a = a(:) - mean(a(:)); b = b(:) - mean(b(:));
r = (a' * b) / (norm(a) * norm(b));
end

function txt = run_diag(diag_file) %#ok<INUSD> read by the diagnostic script
txt = evalc('run(''diag_psf_point_targets.m'')');
close all;
end

function report_stats(fid, label, S)
[Yi, Zi] = meshgrid(S.y_img_vec, S.z_img_vec); gt = S.gt_img;
bg   = gt == 0 & Zi > 0.020 & Zi < 0.045 & abs(Yi) < 0.018;
ring = imdilate(gt > 0, strel('disk', 8)) & ~imdilate(gt > 0, strel('disk', 3)) & bg;
I = 10.^(S.b_comtus / 20);
cnr = @(m) (mean(I(m)) - mean(I(ring))) / sqrt(var(I(m)) + var(I(ring)));
say(fid, '%-22s %9.2f %9.2f %+14.1f', label, cnr(gt == 1), cnr(gt == 2), ...
    20*log10(mean(I(gt == 3)) / mean(I(gt == 2))));
end
