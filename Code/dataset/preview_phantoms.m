%% Preview phantoms from dataset/manifest.csv without running k-Wave
% Builds each sample's medium with cfg.setup_only = true (seconds per sample)
% and draws the tissue map, probes and image field of view.
% Output: dataset/preview_phantoms.png
here = fileparts(mfilename('fullpath')); code_dir = fileparts(here); root = fileparts(code_dir);
T = readtable(fullfile(root, 'dataset', 'manifest.csv'), 'TextType', 'char');
if ~exist('preview_ids', 'var'), preview_ids = 1:12; end
script = fullfile(code_dir, 'simulate_comtus_dvt_v5.m');
cmap = [0.85 0.93 1.00;  % couplant
        1.00 0.85 0.45;  % fat
        0.80 0.45 0.45;  % muscle
        0.85 0.10 0.10;  % artery lumen
        0.20 0.40 0.90;  % vein lumen
        0.55 0.30 0.10;  % thrombus
        1.00 1.00 1.00]; % vessel wall
nc = 3; nr = ceil(numel(preview_ids) / nc);
Ws = cell(1, numel(preview_ids));
for k = 1:numel(preview_ids)
    row = T(T.sample_id == preview_ids(k), :);
    cfg = struct('setup_only', true, 'steer_deg', [-12 0 12], ...
        'probe_y', row.probe_y_mm*1e-3, 'probe_tilt_deg', row.tilt_deg, 'fat_thickness', row.fat_mm*1e-3, ...
        'art', [row.art_y_mm row.art_z_mm row.art_r_mm]*1e-3, 'vein', [row.vein_y_mm row.vein_z_mm row.vein_r_mm]*1e-3, ...
        'clot_frac', row.clot_frac, 'clot_dir_deg', row.clot_dir_deg, 'clot_rim', 0, ...
        'clot_speckle', row.clot_speckle, 'seed', row.seed);
    Ws{k} = setup_workspace(script, cfg);   % the sim script reuses names like k and calls close all
end
fig = figure('Color', 'w', 'Position', [30 30 330*nc 300*nr]);
for k = 1:numel(preview_ids)
    row = T(T.sample_id == preview_ids(k), :); W = Ws{k};
    lab = ones(size(W.Z_grid));                     % couplant
    lab(W.tissue_mask) = 3; lab(W.fat_mask) = 2;
    lab(W.art_wall | W.vein_wall) = 7; lab(W.art_lumen) = 4; lab(W.vein_lumen) = 5; lab(W.clot_region) = 6;
    subplot(nr, nc, k);
    image(W.Y_grid(1,:)*1e3, W.Z_grid(:,1)*1e3, ind2rgb(lab, cmap)); axis image; hold on;
    for p = 1:2
        idx = (p-1)*W.num_elem_per_probe + [1 W.num_elem_per_probe];
        plot(W.elem_pos(idx,2)*1e3, (W.elem_pos(idx,1)-W.x_skin)*1e3, 'k-', 'LineWidth', 3);
    end
    rectangle('Position', [W.y_img_vec(1) W.z_img_vec(1) W.y_img_vec(end)-W.y_img_vec(1) W.z_img_vec(end)-W.z_img_vec(1)]*1e3, ...
              'EdgeColor', 'k', 'LineStyle', '--');
    xlim([-32 32]); ylim([-4 53]);
    title(sprintf('#%d  ph%d pose%d  fat %gmm\n%s clot %.0f%%', row.sample_id, row.phantom_id, ...
          row.pose_id, row.fat_mm, row.clot_type{1}, 100*row.clot_frac), 'FontSize', 8);
    set(gca, 'FontSize', 7);
end
exportgraphics(fig, fullfile(root, 'dataset', 'preview_phantoms.png'), 'Resolution', 110);

function W = setup_workspace(script, cfg) %#ok<INUSD> cfg is read by the script
evalc('run(script)');
names = {'Y_grid', 'Z_grid', 'tissue_mask', 'fat_mask', 'art_wall', 'vein_wall', 'art_lumen', ...
         'vein_lumen', 'clot_region', 'num_elem_per_probe', 'elem_pos', 'x_skin', 'y_img_vec', 'z_img_vec'};
W = struct();
for i = 1:numel(names), W.(names{i}) = eval(names{i}); end
end
