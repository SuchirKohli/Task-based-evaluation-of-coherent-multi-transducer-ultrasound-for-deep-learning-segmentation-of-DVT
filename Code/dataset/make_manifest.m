function T = make_manifest(manifest_file, opts)
%MAKE_MANIFEST  Draw every random parameter of the dataset up front.
%   T = make_manifest()                writes <root>/dataset/manifest.csv
%   T = make_manifest(file, opts)      opts overrides any field of the defaults below
%   T = make_manifest('', 'test')      the independent test set (preset below) ->
%                                      <root>/dataset/test_manifest.csv
%
% One row per sample. A sample = one phantom (anatomy + clot + speckle seed)
% seen with one probe pose. Splits are by PHANTOM, so no anatomy is shared
% between train / val / test.
%
% Reference-run reuse: the reference medium depends only on the probe pose
% and the fat thickness, so both take a few fixed values. With 3 poses x 4
% fat levels there are only 12 distinct references, which the cache in
% cached_reference_run.m computes once and then reuses for every sample.
%
% Every phantom is accepted only if, for ALL poses:
%   - both vessels (wall included) sit at least fat + 1.5 mm below the skin,
%   - both vessels end above z = 50 mm (image ends at 52 mm),
%   - the vessels do not touch (>= 1 mm of tissue between the walls),
%   - >= 90% of each lumen is inside at least one transmitted plane wave
%     (same geometric strip test the beamformer uses).
% With opts.reject_poses only those pose rows are used for the rejection test;
% the remaining poses are simulated for every phantom anyway and the column
% pose_geometry_ok records whether that phantom would have passed at that pose.
%
% Independent test set ('test' preset, decided 2026-12-09, DL/TRAINING_PLAN.md 2.1):
%   40 new phantoms (IDs 101-140, sample IDs from 1001, master seed 2027), clot
%   mix 10/20/10, fat 10 per level, all split 'test'. Poses 1-3 are the training
%   poses; anatomy is rejection-sampled against these ONLY, so the test anatomy
%   follows the training distribution. Poses 4-6 are unseen probe SEPARATIONS
%   for Q2b, simulated for every phantom: 22, 40 and 44 mm (training: 28, 32,
%   34 mm). Their tilt (11-16 deg) and skin radius R = y/sin(tilt) (58-85 mm)
%   stay inside the training range (10-18 deg, 51-92 mm), so separation is the
%   only new factor. (Rejected alternatives: 24 deg tilt puts the probe tip on
%   the grid edge; y 11 mm at 16 deg gives R = 40 mm, a new thigh size.)

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
if nargin < 1, manifest_file = ''; end
if nargin < 2, opts = struct(); end
is_test = ischar(opts) && strcmp(opts, 'test');
if isempty(manifest_file)
    if is_test, base = 'test_manifest.csv'; else, base = 'manifest.csv'; end
    manifest_file = fullfile(root, 'dataset', base);
end
if is_test
    opts = struct('n_phantoms', 40, 'master_seed', 2027, 'split_counts', [0 0 40], ...
        'pid_offset', 100, 'sample_offset', 1000, ...
        'poses', [14 16; 16 10; 17 18; 11 11; 20 16; 22 15], 'reject_poses', 1:3);
end
% Never overwrite an existing manifest: samples on disk were made from it.
if exist(manifest_file, 'file')
    error('make_manifest:exists', '%s exists; delete it first if you really mean to regenerate it', manifest_file);
end

d = struct( ...
    'n_phantoms',   100, ...
    'master_seed',  2026, ...
    'poses',        [14 16; 16 10; 17 18], ...   % [probe_y (mm), inward tilt (deg)]; row 1 = sample001 pose
    'fat_levels_mm',[5 10 15 20], ...
    'split_counts', [70 15 15], ...              % train / val / test phantoms
    'clot_mix',     [0.25 0.50 0.25], ...        % none / partial (25-75%) / occlusive (75-100%)
    'clot_speckle', [0.012 0.024], ...           % clot speckle std range (muscle = 0.020)
    'art_y_mm', [-12 -3],  'art_z_mm', [22 45],  'art_r_mm', [3.5 5.0], ...
    'vein_y_mm', [2 12],   'vein_z_mm', [25 50], 'vein_r_mm', [4.0 6.5], ...
    'steer_deg',    [-12 0 12], ...
    'min_cover',    0.90, ...
    'reject_poses', [], ...                       % [] = all poses
    'pid_offset',   0, ...                        % phantom_id = pid_offset + (1..n); speckle seed 1000 + phantom_id
    'sample_offset', 0);                          % sample_id  = sample_offset + (1..n_rows)
fn = fieldnames(d);
for k = 1:numel(fn)
    if ~isfield(opts, fn{k}), opts.(fn{k}) = d.(fn{k}); end
end

rng(opts.master_seed, 'twister');
nP = opts.n_phantoms;
nPose = size(opts.poses, 1);
if isempty(opts.reject_poses), opts.reject_poses = 1:nPose; end
U = @(r) r(1) + (r(2) - r(1)) * rand();

% Balanced, shuffled assignments
fat_all  = opts.fat_levels_mm(mod(0:nP-1, numel(opts.fat_levels_mm)) + 1);
fat_all  = fat_all(randperm(nP));
n_type   = round(opts.clot_mix * nP); n_type(2) = nP - n_type(1) - n_type(3);
type_all = [repmat({'none'}, 1, n_type(1)), repmat({'partial'}, 1, n_type(2)), ...
            repmat({'occlusive'}, 1, n_type(3))];
type_all = type_all(randperm(nP));
split_names = {'train', 'val', 'test'};
% Stratify the split by clot type, so val and test both contain healthy,
% partial and occlusive cases in the same proportions as train.
split_of = zeros(1, nP);
frac = opts.split_counts / sum(opts.split_counts);
for ty = {'none', 'partial', 'occlusive'}
    idx = find(strcmp(type_all, ty{1}));
    n_val = round(frac(2) * numel(idx)); n_test = round(frac(3) * numel(idx));
    split_of(idx) = [ones(1, numel(idx) - n_val - n_test), 2 * ones(1, n_val), 3 * ones(1, n_test)];
end

rows = cell(nP * nPose, 20);
r = 0;
for pid = 1:nP
    % ---- anatomy: rejection sampling against all poses ----
    for attempt = 1:5000
        art  = [U(opts.art_y_mm),  U(opts.art_z_mm),  U(opts.art_r_mm)];
        vein = [U(opts.vein_y_mm), U(opts.vein_z_mm), U(opts.vein_r_mm)];
        if phantom_ok(art, vein, fat_all(pid), opts, opts.poses(opts.reject_poses, :)), break; end
    end
    if attempt == 5000
        error('make_manifest:reject', 'No valid anatomy for phantom %d (fat %g mm)', pid, fat_all(pid));
    end
    switch type_all{pid}
        case 'none',      cf = 0;
        case 'partial',   cf = U([0.25 0.75]);
        case 'occlusive', cf = U([0.75 1.00]);
    end
    cdir = 360 * rand();
    csp  = U(opts.clot_speckle);
    phid = opts.pid_offset + pid;
    for q = 1:nPose
        r = r + 1;
        rows(r, :) = {opts.sample_offset + r, phid, q, split_names{split_of(pid)}, opts.poses(q,1), opts.poses(q,2), ...
                      fat_all(pid), art(1), art(2), art(3), vein(1), vein(2), vein(3), ...
                      type_all{pid}, cf, cdir, csp, 1000 + phid, ...
                      double(ismember(q, opts.reject_poses)), ...
                      double(phantom_ok(art, vein, fat_all(pid), opts, opts.poses(q, :)))};
    end
end
T = cell2table(rows, 'VariableNames', {'sample_id', 'phantom_id', 'pose_id', 'split', ...
    'probe_y_mm', 'tilt_deg', 'fat_mm', 'art_y_mm', 'art_z_mm', 'art_r_mm', ...
    'vein_y_mm', 'vein_z_mm', 'vein_r_mm', 'clot_type', 'clot_frac', 'clot_dir_deg', ...
    'clot_speckle', 'seed', 'pose_in_rejection', 'pose_geometry_ok'});
% Rejection poses first (all of them for every phantom, then the extra poses),
% so a contiguous block split on Colab (--part 1/2) runs the in-distribution
% samples first. With every pose in the rejection set the order is unchanged.
[~, order] = sortrows([1 - T.pose_in_rejection, T.phantom_id, T.pose_id]);
T = T(order, :);
T.sample_id = opts.sample_offset + (1:height(T)).';
if ~exist(fileparts(manifest_file), 'dir'), mkdir(fileparts(manifest_file)); end
writetable(T, manifest_file);
fprintf('Wrote %d samples (%d phantoms x %d poses) to %s\n', height(T), nP, nPose, manifest_file);
end

% -------------------------------------------------------------------------
function ok = phantom_ok(art, vein, fat_mm, opts, poses)
ok = false;
wall = [0.6 0.5];                                          % artery, vein wall (mm)
v = [art; vein];
% vessels must not touch: >= 1 mm of tissue between the walls
if hypot(art(1) - vein(1), art(2) - vein(2)) < art(3) + wall(1) + vein(3) + wall(2) + 1.0, return; end
% bottom of each vessel above 50 mm
if any(v(:,2) + v(:,3) + wall(:) > 50), return; end
for q = 1:size(poses, 1)
    py = poses(q, 1); th = deg2rad(poses(q, 2));
    R = py / sin(th); zc = R * cos(th);                   % conformal skin circle (as in the script)
    for k = 1:2
        depth_centre = R - hypot(v(k,2) - zc, v(k,1));    % depth of the centre below the skin
        if depth_centre - v(k,3) - wall(k) < fat_mm + 1.5, return; end
        if lumen_coverage(v(k,:), py, th, opts.steer_deg) < opts.min_cover, return; end
    end
end
ok = true;
end

function c = lumen_coverage(vs, py, th, steer_deg)
% Fraction of the lumen inside at least one plane-wave strip
% |u| <= (L/2) cos(alpha), the same test as the beamformer's transmit mask.
L = 64 * 0.5 * 1540 / 3e6 * 1e3;                         % aperture (mm)
[yy, zz] = meshgrid(linspace(-1, 1, 41));
in = yy.^2 + zz.^2 <= 1;
y = vs(1) + vs(3) * yy(in); z = vs(2) + vs(3) * zz(in);
lit = false(size(y));
yc = [-py, py]; tc = [th, -th];
for i = 1:2
    for a = deg2rad(steer_deg)
        t = tc(i) + a;
        u = -z * sin(t) + (y - yc(i)) * cos(t);
        lit = lit | abs(u) <= 0.5 * L * cos(a);
    end
end
c = mean(lit);
end
