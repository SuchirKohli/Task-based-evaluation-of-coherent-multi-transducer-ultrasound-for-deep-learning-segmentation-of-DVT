function fig = plot_comtus_panels(R, gt_img, y_img_vec, z_img_vec, geom, x_skin, is_dvt)
%PLOT_COMTUS_PANELS  5-panel QA figure: ground truth + probes, T1R1, incoherent,
%   CoMTUS DAS, CoMTUS F-DMAS (all at a fixed [-45, 0] dB window).
bg = [0.12 0.16 0.23];
fig = figure('Position', [50, 100, 1700, 360], 'Color', 'w');

ax = subplot(1,5,1);
imagesc(y_img_vec*1e3, z_img_vec*1e3, gt_img); hold on;
set(ax, 'Color', bg);                          % region above the image grid shows as tissue colour
th = abs(geom.probe_tilts(1));
yc = abs(geom.probe_centers(1, 2));
Rt = yc / sin(th); zc = Rt * cos(th);          % conformal skin circle
yy = linspace(-26, 26, 300) * 1e-3;
plot(yy*1e3, (zc - sqrt(Rt^2 - yy.^2))*1e3, 'w:', 'LineWidth', 1);
for p = 1:2
    ii = geom.elem_probe == p;
    plot(geom.elem_pos(ii, 2)*1e3, (geom.elem_pos(ii, 1) - x_skin)*1e3, 'w-', 'LineWidth', 3);
end
axis image; xlim([-26 26]); ylim([min((geom.elem_pos(:,1) - x_skin)*1e3) - 1, 52]);
title('Ground Truth + Probes'); xlabel('Lateral y (mm)'); ylabel('Depth z (mm)');
if is_dvt
    colormap(ax, [bg; 0.94 0.27 0.27; 0.23 0.51 0.96; 0.96 0.62 0.04]);
    clim(ax, [0 3]);
end

panels = {R.b_T1R1, R.b_incoh, R.b_comtus, R.b_fdmas};
titles = {'Probe 1 (T1R1)', 'Incoherent Sum', 'CoMTUS DAS', 'CoMTUS F-DMAS'};
for k = 1:4
    ax = subplot(1,5,k+1);
    imagesc(y_img_vec*1e3, z_img_vec*1e3, panels{k}, [-45 0]);
    title(titles{k}); xlabel('Lateral y (mm)'); axis image; colormap(ax, gray);
end
end
