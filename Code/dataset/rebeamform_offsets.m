function rebeamform_offsets(sample_dir, out_root, sample_ids, conds)
%REBEAMFORM_OFFSETS  Q2a: re-beamform samples with probe 2's ASSUMED pose wrong.
%   rebeamform_offsets(sample_dir, out_root)               all samples, default offsets
%   rebeamform_offsets(sample_dir, out_root, ids, conds)   chosen sample IDs / offsets
%
% Simulates a calibration error of the second view. The channel data (rf_data)
% and the labels are unchanged; only the beamformer is told that probe 2 sits
% somewhere else:
%   shift_mm  translation of probe 2 along its own face (lateral, in the probe's
%             element direction), in mm;
%   axial_mm  translation of probe 2 along its normal (into the tissue), in mm;
%   rot_deg   extra rotation of probe 2 about its centre, in degrees.
% Axial error changes the echo path length almost one-for-one, lateral error
% only by ~sin(angle to the point), so coherent CoMTUS is expected to be far
% more sensitive to the axial component (checked on sample 0001, 2026-12-09).
% Probe 1 is never moved, so T1R1 is identical in every condition: a built-in
% control. T2R2 is still sharp but misplaced, which degrades the incoherent sum;
% the cross paths and coherent CoMTUS lose phase alignment.
% One sign per offset is used (positive); a two-sided study would double the cost.
%
% Default conditions (DL/TRAINING_PLAN.md 4.2, lambda = 0.51 mm at 3 MHz):
%   ax0.05  ax0.10  ax0.25  ax0.50            (mm)
%   lat0.10 lat0.25 lat0.50 lat1.00           (mm)
%   rot1    rot2    rot4                      (deg)
% Random mode (calibration-aware TRAINING data, DL Exp 7/8): a condition with a
% non-empty field rand_seed draws, for every sample, shift ~ U(-shift_mm, shift_mm),
% axial ~ U(-axial_mm, axial_mm), rot ~ U(-rot_deg, rot_deg), all three at once,
% from RandStream('mt19937ar', 'Seed', rand_seed*10000 + sample_id): reproducible and
% independent of the order the samples are processed in. The values used are saved in
% bf_offset and appended to out_root/<name>/offsets.csv.
% Output: out_root/<name>/sample_XXXX.mat (-v7.3) with b_T1R1, b_T2R2, b_incoh,
% b_comtus, b_fdmas, sub_iq, gt_img, cfg and bf_offset, which is what
% DL/build_dataset_h5.py reads (one --cond per folder). Finished files are skipped;
% each file is written as .part first, so the batch can be stopped any time.

here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));
if nargin < 3 || isempty(sample_ids)
    f = dir(fullfile(sample_dir, 'sample_*.mat'));
    sample_ids = sort(cellfun(@(s) sscanf(s, 'sample_%d.mat'), {f.name}));
end
if nargin < 4 || isempty(conds)
    conds = struct('name', {}, 'shift_mm', {}, 'axial_mm', {}, 'rot_deg', {});
    for s = [0.05 0.10 0.25 0.50]
        conds(end+1) = struct('name', sprintf('ax%.2f', s), 'shift_mm', 0, 'axial_mm', s, 'rot_deg', 0); %#ok<AGROW>
    end
    for s = [0.10 0.25 0.50 1.00]
        conds(end+1) = struct('name', sprintf('lat%.2f', s), 'shift_mm', s, 'axial_mm', 0, 'rot_deg', 0); %#ok<AGROW>
    end
    for r = [1 2 4]
        conds(end+1) = struct('name', sprintf('rot%g', r), 'shift_mm', 0, 'axial_mm', 0, 'rot_deg', r); %#ok<AGROW>
    end
end
if ~isfield(conds, 'rand_seed'), [conds.rand_seed] = deal([]); end
for c = 1:numel(conds)
    if ~isfield(conds, 'axial_mm') || isempty(conds(c).axial_mm), conds(c).axial_mm = 0; end
    if ~exist(fullfile(out_root, conds(c).name), 'dir'), mkdir(fullfile(out_root, conds(c).name)); end
end
log_file = fullfile(out_root, 'rebeamform_log.txt');

t_all = tic;
for sid = sample_ids(:).'
    in_file = fullfile(sample_dir, sprintf('sample_%04d.mat', sid));
    todo = arrayfun(@(c) ~exist(fullfile(out_root, c.name, sprintf('sample_%04d.mat', sid)), 'file'), conds);
    if ~any(todo), continue; end
    S = load(in_file, 'rf_data', 'geom', 'cfg', 'y_img_vec', 'z_img_vec', 'x_skin', 'alpha_np', 'gt_img');
    for c = find(todo)
        t1 = tic;
        off = conds(c);
        if ~isempty(off.rand_seed)
            rs = RandStream('mt19937ar', 'Seed', off.rand_seed * 10000 + sid);
            u = 2 * rand(rs, 1, 3) - 1;
            off.shift_mm = u(1) * conds(c).shift_mm;
            off.axial_mm = u(2) * conds(c).axial_mm;
            off.rot_deg  = u(3) * conds(c).rot_deg;
            csv_file = fullfile(out_root, off.name, 'offsets.csv');
            if ~exist(csv_file, 'file')
                fid = fopen(csv_file, 'w'); fprintf(fid, 'sample_id,shift_mm,axial_mm,rot_deg\n'); fclose(fid);
            end
            fid = fopen(csv_file, 'a');
            fprintf(fid, '%d,%.6f,%.6f,%.6f\n', sid, off.shift_mm, off.axial_mm, off.rot_deg); fclose(fid);
        end
        geom = offset_probe2(S.geom, off.shift_mm * 1e-3, off.axial_mm * 1e-3, deg2rad(off.rot_deg));
        R = comtus_reconstruct(S.rf_data, geom, S.cfg, S.y_img_vec, S.z_img_vec, S.x_skin, S.alpha_np);
        b_T1R1 = R.b_T1R1; b_T2R2 = R.b_T2R2; b_incoh = R.b_incoh; %#ok<NASGU>
        b_comtus = R.b_comtus; b_fdmas = R.b_fdmas; sub_iq = R.sub_iq; gt_img = S.gt_img; %#ok<NASGU>
        cfg = S.cfg; bf_offset = off; %#ok<NASGU>
        out_file = fullfile(out_root, conds(c).name, sprintf('sample_%04d.mat', sid));
        save([out_file '.part'], 'b_T1R1', 'b_T2R2', 'b_incoh', 'b_comtus', 'b_fdmas', 'sub_iq', ...
             'gt_img', 'cfg', 'bf_offset', '-v7.3');
        movefile([out_file '.part'], out_file);
        msg = sprintf('%s  sample %04d  %-8s OK  %.1f s', datestr(now, 'yyyy-mm-dd HH:MM'), sid, ...
                      conds(c).name, toc(t1)); %#ok<TNOW1,DATST>
        fid = fopen(log_file, 'a'); fprintf(fid, '%s\n', msg); fclose(fid);
    end
    fprintf('sample %04d done (%.1f min elapsed)\n', sid, toc(t_all) / 60);
end
fprintf('rebeamform_offsets finished: %.1f min\n', toc(t_all) / 60);
end

function g = offset_probe2(g, shift, axial, rot)
% Move probe 2 in the beamformer's geometry: rotate about its centre by rot,
% then translate by shift along its (new) face and by axial along its normal.
if shift == 0 && axial == 0 && rot == 0, return; end
th0 = g.probe_tilts(2);
th  = th0 + rot;
t0  = [-sin(th0), cos(th0)];                 % face direction before (as in the script)
t1  = [-sin(th),  cos(th)];                  % after rotation
n1  = [ cos(th),  sin(th)];                  % normal, pointing into the tissue (+depth)
c0  = g.probe_centers(2, :);
c1  = c0 + shift * t1 + axial * n1;
idx = find(g.elem_probe == 2);
loc = (g.elem_pos(idx, :) - c0) * t0.';      % element coordinates along the face
g.elem_pos(idx, :) = c1 + loc * t1;
g.probe_centers(2, :) = c1;
g.probe_tilts(2) = th;
end
