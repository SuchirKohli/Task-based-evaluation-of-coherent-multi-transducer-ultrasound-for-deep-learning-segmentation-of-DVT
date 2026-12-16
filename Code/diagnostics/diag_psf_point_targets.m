%% Point-target PSF diagnostic for the v4 -> v5 blur investigation
%  1. Runs simulate_comtus_dvt_v5 on 7 point scatterers (homogeneous medium,
%     no fat, single 0 deg plane wave -> 4 k-Wave runs).
%  2. Re-beamforms the SAME channel data with the v4 ('legacy') and v5 ('iq')
%     beamformers on the 256 x 256 grid for a visual A/B.
%  3. Measures position error and -6 dB axial/lateral PSF widths on a fine
%     local grid, and estimates any residual k-Wave timing offset.
%  Results are written to output/psf_points_diag.png and printed.
clear cfg; clc;
here = fileparts(mfilename('fullpath'));
code_dir = fileparts(here);
addpath(code_dir);

% diag_file can be set before running to analyse another point-target run
% (e.g. one simulated on Colab at a different ppw); default = the v5 run.
if ~exist('diag_file', 'var') || isempty(diag_file)
    diag_file = fullfile(fileparts(code_dir), 'output', 'psf_points_v5diag.mat');
end
if ~exist(diag_file, 'file')
    cfg = struct('phantom', 'points', 'tag', 'v5diag', 'fat_thickness', 0, ...
                 'speckle_std', 0, 'steer_deg', 0);
    run(fullfile(code_dir, 'simulate_comtus_dvt_v5.m'));
end
S = load(diag_file);
geom = S.geom; x_skin = S.x_skin;
pts  = [15 0; 25 -10; 25 0; 25 10; 35 -5; 35 5; 45 0] * 1e-3;   % [z y]

% ---- (A) visual A/B on the 256 x 256 grid --------------------------------
[Yi, Zi] = meshgrid(S.y_img_vec, S.z_img_vec);
leg = comtus_beamform(S.rf_data, geom, Yi, Zi + x_skin, struct('mode', 'legacy'));
iq  = comtus_beamform(S.rf_data, geom, Yi, Zi + x_skin, struct('mode', 'iq'));
db  = @(e) max(20*log10(e / max(e(:))), -45);
leg_T1R1   = abs(hilbert(leg.sub(:,:,1,1)));
leg_comtus = abs(hilbert(leg.sub(:,:,1,1) + 2*leg.sub(:,:,1,2) + 2*leg.sub(:,:,2,1) + leg.sub(:,:,2,2)));
iq_T1R1    = abs(iq.sub(:,:,1,1));
iq_comtus  = abs(iq.sub(:,:,1,1) + 2*iq.sub(:,:,1,2) + 2*iq.sub(:,:,2,1) + iq.sub(:,:,2,2));

fig = figure('Color', 'w', 'Position', [50 50 1400 360]);
P = {leg_T1R1, iq_T1R1, leg_comtus, iq_comtus};
T = {'v4 beamformer: T1R1', 'v5 IQ beamformer: T1R1', 'v4 beamformer: CoMTUS', 'v5 IQ beamformer: CoMTUS'};
for k = 1:4
    subplot(1,4,k); imagesc(S.y_img_vec*1e3, S.z_img_vec*1e3, db(P{k}), [-45 0]);
    axis image; colormap gray; title(T{k}); xlabel('y (mm)'); ylabel('z (mm)');
    hold on; plot(pts(:,2)*1e3, pts(:,1)*1e3, 'r+', 'MarkerSize', 4);
end
[~, diag_stem] = fileparts(diag_file);
if strcmp(diag_stem, 'psf_points_v5diag'), diag_png = 'psf_points_diag.png'; else, diag_png = [diag_stem '_diag.png']; end
exportgraphics(fig, fullfile(fileparts(code_dir), 'output', diag_png), 'Resolution', 150);

% ---- (B) quantitative PSF on a fine local grid ---------------------------
h = 3e-3; d = 0.02e-3;                         % +/-3 mm window, 20 um pixels
names = {'T1R1', 'CoMTUS'};
fprintf('\n%-6s %-12s %8s %8s %9s %9s\n', 'path', 'point(z,y)', 'dz(mm)', 'dy(mm)', 'FWHMax', 'FWHMlat');
dz_err = [];
for q = 1:size(pts, 1)
    zv = pts(q,1) + (-h:d:h); yv = pts(q,2) + (-h:d:h);
    [Yl, Zl] = meshgrid(yv, zv);
    b = comtus_beamform(S.rf_data, geom, Yl, Zl + x_skin, struct('mode', 'iq'));
    E = {abs(b.sub(:,:,1,1)), abs(b.sub(:,:,1,1) + 2*b.sub(:,:,1,2) + 2*b.sub(:,:,2,1) + b.sub(:,:,2,2))};
    for k = 1:2
        e = E{k};
        if max(e(:)) == 0, continue; end
        [~, im] = max(e(:)); [iz, iy] = ind2sub(size(e), im);
        ax = e(:, iy) / e(iz, iy); la = e(iz, :) / e(iz, iy);
        fw = @(v) d * nnz(v >= 0.5);
        fprintf('%-6s (%4.0f,%4.0f)  %8.3f %8.3f %9.3f %9.3f\n', names{k}, pts(q,1)*1e3, pts(q,2)*1e3, ...
            (zv(iz)-pts(q,1))*1e3, (yv(iy)-pts(q,2))*1e3, fw(ax)*1e3, fw(la)*1e3);
        if k == 1, dz_err(end+1) = zv(iz) - pts(q,1); end %#ok<AGROW>
    end
end
fprintf('\nMedian T1R1 axial position error: %.3f mm (-> timing offset %.1f ns)\n', ...
        median(dz_err)*1e3, 2*median(dz_err)/1540*1e9);

% ---- (C) timing calibration: scan an extra offset on the stored data -----
% Recommended cfg.kwave_t_offset = offset (relative to the uncalibrated
% pulse-peak time) that zeroes the median CoMTUS axial position error.
cal_pts = [25 -10; 25 0; 25 10; 35 -5; 35 5; 45 0] * 1e-3;
t_used  = S.cfg.kwave_t_offset;                 % offset already inside geom.t_peak
offs = (-300:10:300) * 1e-9; med_err = zeros(size(offs)); dd = 0.01e-3; hh = 1e-3;
for k = 1:numel(offs)
    g = geom; g.t_peak = geom.t_peak - t_used + offs(k); e_k = zeros(1, size(cal_pts, 1));
    for q = 1:size(cal_pts, 1)
        zv = cal_pts(q,1) + (-hh:dd:hh); yv = cal_pts(q,2) + (-hh:dd:hh); [Yl, Zl] = meshgrid(yv, zv);
        b = comtus_beamform(S.rf_data, g, Yl, Zl + x_skin, struct('mode', 'iq'));
        e = abs(b.sub(:,:,1,1) + 2*b.sub(:,:,1,2) + 2*b.sub(:,:,2,1) + b.sub(:,:,2,2));
        [~, im] = max(e(:)); [iz, ~] = ind2sub(size(e), im); e_k(q) = zv(iz) - cal_pts(q,1);
    end
    med_err(k) = median(e_k);
end
[~, kbest] = min(abs(med_err));
fprintf('\nTiming scan: median CoMTUS axial error is %+.3f mm at offset 0, %+.3f mm at %+.0f ns\n', ...
        med_err(offs == 0) * 1e3, med_err(kbest) * 1e3, offs(kbest) * 1e9);
fprintf('RECOMMENDED cfg.kwave_t_offset = %.0fe-9\n', offs(kbest) * 1e9);
