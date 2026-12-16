%% Re-run reconstruction on saved v5 channel data (no k-Wave runs).
%  Use after changing beamforming/post-processing (comtus_beamform.m,
%  comtus_reconstruct.m). Overwrites the images and figure in the .mat/.png
%  but keeps rf_data, geom, cfg and gt_img.
%     >> mat_file = 'output/comtus_dvt_sample001_v5.mat'; run('Code/rebeamform_v5.m')
%  Any cfg field can be overridden by defining cfg_override before running.
here = fileparts(mfilename('fullpath'));
addpath(here);
if ~exist('mat_file', 'var')
    mat_file = fullfile(fileparts(here), 'output', 'comtus_dvt_sample001_v5.mat');
end
S = load(mat_file);
cfg = S.cfg;
if ~isfield(cfg, 'cov_floor'), cfg.cov_floor = 0.25; end
if exist('cfg_override', 'var')
    f = fieldnames(cfg_override);
    for k = 1:numel(f), cfg.(f{k}) = cfg_override.(f{k}); end
end
if isfield(S, 'alpha_np'), alpha_np = S.alpha_np; else, alpha_np = 0.50 * 3^1.5 / 8.686 * 100; end

R = comtus_reconstruct(S.rf_data, S.geom, cfg, S.y_img_vec, S.z_img_vec, S.x_skin, alpha_np);
fig = plot_comtus_panels(R, S.gt_img, S.y_img_vec, S.z_img_vec, S.geom, S.x_skin, strcmpi(cfg.phantom, 'dvt'));

b_T1R1 = R.b_T1R1; b_T2R2 = R.b_T2R2; b_incoh = R.b_incoh; %#ok<NASGU>
b_comtus = R.b_comtus; b_fdmas = R.b_fdmas; sub_iq = R.sub_iq; sub_rf = real(sub_iq); %#ok<NASGU>
save(mat_file, 'b_T1R1', 'b_T2R2', 'b_incoh', 'b_comtus', 'b_fdmas', 'sub_iq', 'sub_rf', ...
     'cfg', 'alpha_np', '-append');
[p, n] = fileparts(mat_file);
exportgraphics(fig, fullfile(p, [n '.png']), 'Resolution', 150);
fprintf('Re-beamformed %s\n', mat_file);
