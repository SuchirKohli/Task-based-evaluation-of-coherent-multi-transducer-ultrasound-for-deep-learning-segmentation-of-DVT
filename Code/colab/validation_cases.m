function V = validation_cases()
%VALIDATION_CASES  The Colab validation runs (used by export_ and import_validation_set.m).
%
%  dvt_ppw4    sample001 exactly (5 angles, 4 PPW): must reproduce the MATLAB
%              result output/comtus_dvt_sample001_v5.mat channel for channel.
%  points_ppwN point targets (no fat, no speckle, 0 deg, as diag_psf_point_targets.m)
%              at 4, 5 and 6 PPW: timing calibration and resolution per grid.
%  dvt_ppw5/6  sample001 anatomy on finer grids: image quality vs cost.
out = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'output', 'colab_validation');
pts = struct('phantom', 'points', 'fat_thickness', 0, 'speckle_std', 0, 'steer_deg', 0);
V = struct('name', {}, 'cfg', {});
V(end+1) = struct('name', 'dvt_ppw4', 'cfg', struct());
for ppw = [4 5 6]
    c = pts; c.ppw = ppw;
    V(end+1) = struct('name', sprintf('points_ppw%d', ppw), 'cfg', c); %#ok<AGROW>
end
for ppw = [5 6]
    V(end+1) = struct('name', sprintf('dvt_ppw%d', ppw), 'cfg', struct('ppw', ppw)); %#ok<AGROW>
end
for k = 1:numel(V)
    V(k).cfg.tag = V(k).name;
    V(k).cfg.out_file = fullfile(out, [V(k).name '.mat']);
    V(k).cfg.ref_cache = false;
end
end
