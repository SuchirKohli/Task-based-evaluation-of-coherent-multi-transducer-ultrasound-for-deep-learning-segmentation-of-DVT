%% ========================================================================
%  2D Dual-Transducer (CoMTUS) Vascular & DVT Simulation in k-Wave (v5)
%
%  Fixes for the blur / graininess / streaks diagnosed in v4
%  (full reasoning and measurements in ../README.md):
%    1. IQ (analytic-signal) beamforming: Hilbert transform each channel in
%       TIME before DAS. v4 beamformed real RF onto a 256-row grid
%       (dz = 0.17 mm) that cannot represent the 2*f0/c = 3.9 cyc/mm RF
%       carrier (Nyquist 2.9 cyc/mm), so hilbert() along z saw aliased data
%       in ALL panels, not only F-DMAS.
%    2. Grid supports the pulse bandwidth: ppw 3.5 -> 4 and filterTimeSeries
%       cut-off 3.5 MHz -> 4.6 MHz (k-Wave computes it from the slowest
%       medium, fat at 1478 m/s). v4 low-passed 32% of the 2-cycle pulse's
%       energy away (its -6 dB band reaches 4.7 MHz), lengthening the pulse.
%    3. Zero-phase source filter + measured pulse-peak time. v4's causal
%       filter added ~1 cycle (0.34 us) of delay the beamformer ignored.
%    4. Conformal skin + couplant: v4's horizontal fat boundary sliced
%       through the tilted arrays, and speckle sat behind the probes.
%    5. Layered reference medium (couplant + fat, no speckle/vessels) so
%       reference subtraction also cancels probe-to-probe cross-talk that
%       travels through fat (the ring artefacts at the top of v4 CoMTUS).
%    6. Transmit apodisation + transmit-insonification mask, and coverage
%       normalisation with a 25% floor instead of v4's per-pixel w_sum
%       division (which turned 1-2-element pixels into long streaks).
%    7. Element-wise analytic-domain F-DMAS (no 2*f0 grid Nyquist issue).
%    8. Reference runs cached on disk (output/ref_cache), reused only when
%       every k-Wave input is byte-identical (cached_reference_run.m).
%
%  To override settings, define a struct `cfg` before running this script
%  (see diagnostics/diag_psf_point_targets.m).
% =========================================================================
if ~exist('cfg', 'var'), cfg = struct(); end
clc; close all;

% ---------------- default configuration ----------------
defaults = struct( ...
    'phantom',      'dvt', ...          % 'dvt' or 'points'
    'tag',          'v5', ...           % output file tag
    'f0',           3.0e6, ...
    'num_cycles',   2, ...
    'ppw',          4.0, ...            % grid points per wavelength at f0
    'filter_ppw',   2.5, ...            % source low-pass cut-off in PPW (-> 4.6 MHz with fat as slowest medium)
    'cfl',          0.3, ...
    'steer_deg',    linspace(-12, 12, 5), ...
    'tx_tukey',     0.3, ...            % transmit apodisation taper fraction
    'ref_mode',     'layered', ...      % 'layered' or 'homogeneous' (v4)
    'speckle_std',  0.020, ...
    'fat_thickness',0.008, ...
    'c_bf',         1540, ...
    'f_number',     0.75, ...
    'snr_db',       Inf, ...            % e.g. 30 to add electronic noise
    'kwave_t_offset', -190e-9, ...          % empirical echo-timing calibration (diagnostics/diag_psf_point_targets.m; f0=3 MHz, 2 cycles, ppw=4) - recalibrate if these change
    'use_parpool',  false, ...          % RAM-limited laptop: run serially (FFT is multithreaded)
    'cov_floor',    0.25, ...           % coverage-normalisation floor (0 = off); see comtus_reconstruct.m
    'ref_cache',    true, ...           % reuse reference runs from output/ref_cache when inputs are byte-identical
    'setup_only',   false, ...          % true: build grid/media/array and stop before k-Wave (for figures)
    ... % ---- per-sample geometry (defaults reproduce comtus_dvt_sample001_v5) ----
    'probe_y',      0.014, ...          % probe centres at y = -/+probe_y (m)
    'probe_tilt_deg', 16, ...           % inward tilt of each probe (deg)
    'art',          [-0.007 0.030 0.0042], ...   % artery [y z r] (m), z below probe-centre plane
    'vein',         [ 0.005 0.034 0.0052], ...   % vein   [y z r] (m)
    'clot_frac',    NaN, ...            % fraction of the vein lumen filled by clot (0..1); NaN = use clot_offset
    'clot_dir_deg', 0, ...              % direction the clot grows from (0 = +y wall, 90 = deep wall)
    'clot_offset',  -0.0005, ...        % chord position (m) used when clot_frac is NaN (v5 default: half-disc)
    'clot_rim',     0.0003, ...         % blood rim between clot and wall (m); 0 = wall-attached (mural)
    'clot_speckle', 0.016, ...          % clot density speckle std (muscle uses speckle_std)
    'seed',         42, ...             % speckle random seed
    'out_file',     '', ...             % '' = output/<default name>; otherwise full path of the .mat to write
    'make_figure',  true, ...           % false in batch mode (no PNG)
    'kwave_engine', 'matlab', ...       % 'matlab' (kspaceFirstOrder2D) or 'cpp' (compiled OpenMP binary, ~2.6x faster here)
    'kwave_bin_dir', fullfile(getenv('HOME'), 'kwave_bin'), ...   % folder with kspaceFirstOrder-OMP.sh (cpp engine)
    'colab_export', '', ...             % folder: write this sample's k-Wave inputs for the Colab GPU worker, then stop
    'colab_import', '', ...             % file: channel data from the Colab worker; beamform it instead of running k-Wave
    'speckle_ref_ppw', 4);              % speckle std is given for this grid; scaled by ppw/speckle_ref_ppw (see section 3)
fn = fieldnames(defaults);
for k = 1:numel(fn)
    if ~isfield(cfg, fn{k}), cfg.(fn{k}) = defaults.(fn{k}); end
end

%% 0. OUTPUT DIRECTORY SETUP
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir), script_dir = pwd; end
[~, folder_name] = fileparts(script_dir);
if strcmpi(folder_name, 'Code'), main_dir = fileparts(script_dir); else, main_dir = script_dir; end
out_dir = fullfile(main_dir, 'output');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
addpath(script_dir);

%% 1. PHYSICAL & GRID PARAMETERS
f0      = cfg.f0;
c0      = 1540;
rho0    = 1050;
lambda  = c0 / f0;
dx      = lambda / cfg.ppw;   dy = dx;

pml_size = 20;
% Total grid sizes (incl. PML) chosen to factor into {2,3,5} at 4 PPW:
%   480 = 2^5*3*5 (56.5 mm axial), 540 = 2^2*3^3*5 (64.2 mm lateral)
Nx_tot = 2 * round(0.5 * 56.5e-3 / dx) + 2*pml_size;  Nx_tot = nextGood(Nx_tot);
Ny_tot = 2 * round(0.5 * 64.2e-3 / dx) + 2*pml_size;  Ny_tot = nextGood(Ny_tot);
Nx = Nx_tot - 2*pml_size;
Ny = Ny_tot - 2*pml_size;
kgrid = kWaveGrid(Nx, dx, Ny, dy);

x_skin  = kgrid.x_vec(1) + 4e-3;   % depth origin (probe centres), global x
Z_grid  = kgrid.x - x_skin;
Y_grid  = kgrid.y;

%% 2. ARRAY GEOMETRY (needed first: the skin surface conforms to the probes)
num_elem_per_probe = 64;
pitch      = 0.5 * lambda;
elem_width = 0.85 * pitch;
aperture   = num_elem_per_probe * pitch;
probe_y    = [-cfg.probe_y, +cfg.probe_y];
probe_tilts = deg2rad([+cfg.probe_tilt_deg, -cfg.probe_tilt_deg]);
probe_centers = [x_skin, probe_y(1); x_skin, probe_y(2)];

elem_local = ((0:num_elem_per_probe-1) - (num_elem_per_probe-1)/2).' * pitch;
total_elem = 2 * num_elem_per_probe;
elem_pos   = zeros(total_elem, 2);
elem_probe = [ones(num_elem_per_probe,1); 2*ones(num_elem_per_probe,1)];

karray = kWaveArray('BLITolerance', 0.05, 'UpsamplingRate', 10);
idx = 0;
for p = 1:2
    th = probe_tilts(p);
    t_vec = [-sin(th), cos(th)];
    for e = 1:num_elem_per_probe
        idx = idx + 1;
        cpt = probe_centers(p, :) + elem_local(e) * t_vec;
        karray.addLineElement(cpt - 0.5*elem_width*t_vec, cpt + 0.5*elem_width*t_vec);
        elem_pos(idx, :) = cpt;
    end
end

%% 3. HETEROGENEOUS PHANTOM WITH CONFORMAL SKIN
% Skin = circle (thigh cross-section) tangent to both probe faces at their
% centres: R = |y_c| / sin(theta). For +/-14 mm and 16 deg, R = 50.8 mm.
R_thigh  = abs(probe_y(2)) / sin(abs(probe_tilts(1)));
zc_thigh = R_thigh * cos(abs(probe_tilts(1)));          % circle centre depth
depth_below_skin = R_thigh - sqrt((Z_grid - zc_thigh).^2 + Y_grid.^2);
tissue_mask = depth_below_skin >= 0;
fat_mask    = tissue_mask & (depth_below_skin < cfg.fat_thickness);

rng(cfg.seed);
sound_speed_map = c0 * ones(Nx, Ny);
density_map     = rho0 * ones(Nx, Ny);
sound_speed_map(fat_mask) = 1478;
density_map(fat_mask)     = 950;

% Reference medium: couplant + fat layer, NO speckle, NO vessels.
medium_ref.sound_speed = sound_speed_map;
medium_ref.density     = density_map;
if strcmpi(cfg.ref_mode, 'homogeneous')
    medium_ref.sound_speed = c0;
    medium_ref.density     = rho0;
end

gt_mask = zeros(Nx, Ny, 'uint8');
switch lower(cfg.phantom)
    case 'dvt'
        % Speckle only inside tissue (couplant behind/around probes is clean)
        % Speckle = independent density fluctuation per grid cell. Backscattered
        % power scales with std^2 x cell area, so std is scaled by ppw/speckle_ref_ppw
        % to keep tissue and clot echogenicity the same on a finer grid (factor 1 at
        % the validated ppw = 4).
        spk = cfg.ppw / cfg.speckle_ref_ppw;
        density_map(tissue_mask) = density_map(tissue_mask) .* ...
            (1 + spk * cfg.speckle_std * randn(nnz(tissue_mask), 1));

        art_y = cfg.art(1); art_z = cfg.art(2); art_r = cfg.art(3);
        dist_art  = sqrt((Y_grid - art_y).^2 + (Z_grid - art_z).^2);
        art_lumen = dist_art < art_r;
        art_wall  = (dist_art >= art_r) & (dist_art <= art_r + 0.0006);

        vein_y = cfg.vein(1); vein_z = cfg.vein(2); vein_r = cfg.vein(3);
        dist_vein  = sqrt((Y_grid - vein_y).^2 + (Z_grid - vein_z).^2);
        vein_lumen = dist_vein < vein_r;
        vein_wall  = (dist_vein >= vein_r) & (dist_vein <= vein_r + 0.0005);
        % Clot = the part of the (rim-shrunk) lumen beyond a chord. The chord is
        % perpendicular to direction clot_dir_deg; its position comes from
        % clot_frac (area fraction) or, if that is NaN, from clot_offset.
        r_c = vein_r - cfg.clot_rim;
        phi = deg2rad(cfg.clot_dir_deg);
        u_c = (Y_grid - vein_y) * cos(phi) + (Z_grid - vein_z) * sin(phi);
        if isnan(cfg.clot_frac)
            d_c = cfg.clot_offset;
        else
            d_c = r_c * chord_for_area_fraction(cfg.clot_frac);
        end
        clot_region = (dist_vein < r_c) & (u_c > d_c);

        sound_speed_map(art_lumen | vein_lumen) = 1555;
        density_map(art_lumen | vein_lumen)     = 1056;
        sound_speed_map(art_wall | vein_wall)   = 1640;
        density_map(art_wall | vein_wall)       = 1180;
        sound_speed_map(clot_region)            = 1565;
        density_map(clot_region) = 1075 * (1 + spk * cfg.clot_speckle * randn(nnz(clot_region), 1));

        gt_mask(art_lumen)   = 1;
        gt_mask(vein_lumen)  = 2;
        gt_mask(clot_region) = 3;
    case 'points'
        % Point-target PSF phantom (homogeneous unless fat_thickness > 0)
        pts = [15 0; 25 -10; 25 0; 25 10; 35 -5; 35 5; 45 0] * 1e-3;   % [z y]
        for q = 1:size(pts, 1)
            [~, iz] = min(abs(Z_grid(:,1) - pts(q,1)));
            [~, iy] = min(abs(Y_grid(1,:) - pts(q,2)));
            density_map(iz, iy) = rho0 * 1.5;
            gt_mask(iz, iy) = q;
        end
    otherwise
        error('Unknown phantom "%s"', cfg.phantom);
end

medium.sound_speed = sound_speed_map;
medium.density     = density_map;
medium.alpha_coeff = 0.50;   medium.alpha_power = 1.5;
medium_ref.alpha_coeff = 0.50; medium_ref.alpha_power = 1.5;

%% 4. IMAGE GRID & SIMULATION LENGTH
nz_img = 256; ny_img = 256;
z_img_vec = linspace(0.008, 0.052, nz_img);
y_img_vec = linspace(-0.026, 0.026, ny_img);
[Y_img, Z_img] = meshgrid(y_img_vec, z_img_vec);
X_img_global   = Z_img + x_skin;

steer_angles = deg2rad(cfg.steer_deg(:).');
num_angles   = numel(steer_angles);

% Longest geometric round trip over the pixels each plane wave actually
% insonifies (the beamformer's transmit mask zeroes all other pixels)
max_tof = 0;
for i = 1:2
    for a = 1:num_angles
        th = probe_tilts(i) + steer_angles(a);
        dT = (X_img_global - x_skin) * cos(th) + (Y_img - probe_y(i)) * sin(th);
        uu = abs(-(X_img_global - x_skin) * sin(th) + (Y_img - probe_y(i)) * cos(th));
        lit = uu <= 0.5 * aperture * cos(steer_angles(a));
        for h = [1, num_elem_per_probe, num_elem_per_probe+1, total_elem]
            dR = hypot(X_img_global - elem_pos(h,1), Y_img - elem_pos(h,2));
            max_tof = max(max_tof, max(dT(lit) + dR(lit)));
        end
    end
end
% fat (1478 m/s) is only the first 8 mm -> 3% margin on c, plus steering
% delay (<= aperture*sin(12deg)/c0 = 2.2 us) and pulse length
t_end = 1.03 * max_tof / c0 + 4e-6;
kgrid.makeTime(medium.sound_speed, cfg.cfl, t_end);   % CFL w.r.t. max c (walls, 1640 m/s)
fprintf('Grid %d x %d (+PML), dx = %.3f mm, dt = %.2f ns, Nt = %d\n', ...
        Nx, Ny, dx*1e3, kgrid.dt*1e9, kgrid.Nt);

%% 5. TRANSMIT PULSE (zero-phase filtered, measured peak time)
pad  = 40;                                  % room for the zero-phase filter's pre-ringing
tail = 300;                                 % trailing zeros: the FIR filter is far longer than the
                                            % ~29-sample burst; without them the filtered output is
                                            % truncated/wrapped (-7 dB at f0, +8 dB at 0.5 MHz)
base = [toneBurst(1/kgrid.dt, f0, cfg.num_cycles, 'SignalOffset', pad), zeros(1, tail)];
base = filterTimeSeries(kgrid, medium_ref, base, 'ZeroPhase', true, 'PPW', cfg.filter_ppw);
base = base(1:find(abs(base) > 1e-4 * max(abs(base)), 1, 'last'));   % drop the silent tail
[~, i_pk] = max(abs(hilbert(base)));
t_peak = (i_pk - 1) * kgrid.dt + cfg.kwave_t_offset;
fprintf('Pulse envelope peak at %.3f us after emission start\n', t_peak*1e6);

% Transmit apodisation (Tukey) to soften plane-wave edge waves
nT = num_elem_per_probe; r = cfg.tx_tukey;
u  = (0:nT-1).' / (nT-1);
tx_apod = ones(nT, 1);
if r > 0
    lo = u < r/2;       tx_apod(lo) = 0.5 * (1 + cos(2*pi/r * (u(lo) - r/2)));
    hi = u >= 1 - r/2;  tx_apod(hi) = 0.5 * (1 + cos(2*pi/r * (u(hi) - 1 + r/2)));
end

if cfg.setup_only
    % Stop before any k-Wave run: the workspace now holds the full setup
    % (grid, media, array, image grid, pulse). Used by report/make_setup_figures.m.
    fprintf('setup_only = true: stopping before acquisition.\n');
    return
end

%% 6. ACQUISITION
ref_cache_dir = '';
if cfg.ref_cache, ref_cache_dir = fullfile(out_dir, 'ref_cache'); end
n_ref_hits = 0;
source_amp = 1.0e6;
p_mask = karray.getArrayBinaryMask(kgrid);
sensor.mask = p_mask;
% Per-angle transmit delays (integer samples per element) and the time the
% wavefront leaves the probe centre
tx_offset  = zeros(1, num_angles);
shifts_all = zeros(nT, num_angles);
for a = 1:num_angles
    tx_delays        = elem_local * sin(steer_angles(a)) / c0;
    tx_offset(a)     = -min(tx_delays);
    shifts_all(:, a) = round((tx_delays - min(tx_delays)) / kgrid.dt);
end

if ~isempty(cfg.colab_export)
    % Write everything the Colab worker needs for this sample's k-Wave runs, then
    % stop. Probe geometry (source/sensor maps) and reference media are shared
    % between samples, so they go to separate files named by an MD5 of their
    % inputs and are written only once. See colab/kwave_colab_worker.py.
    colab_export_sample(cfg, kgrid, medium, medium_ref, karray, p_mask, base, ...
        shifts_all, tx_apod, source_amp, nT, num_angles, pml_size, elem_pos, probe_tilts);
    return
end
input_args = {'PMLInside', false, 'PMLSize', pml_size, 'DataCast', 'single', 'PlotSim', false};
% Solver: MATLAB k-Wave, or the compiled C++ (OpenMP) k-Wave binary through
% kspaceFirstOrder2DC. They agree to 0.9997 correlation (0.5 ns delay, +1.6%
% gain; README 2026-12-06), so the engine is part of the reference-cache key
% and one dataset should use one engine throughout.
switch lower(cfg.kwave_engine)
    case 'matlab'
        engine = struct('name', 'matlab', 'args', {{}});
        run_kwave = @(med, src) kspaceFirstOrder2D(kgrid, med, src, sensor, input_args{:});
    case 'cpp'
        engine = struct('name', 'cpp', 'args', {{'PMLInside', false, 'PMLSize', pml_size, ...
            'BinaryPath', cfg.kwave_bin_dir, 'BinaryName', 'kspaceFirstOrder-OMP.sh'}});
        run_kwave = @(med, src) kspaceFirstOrder2DC(kgrid, med, src, sensor, engine.args{:});
    otherwise
        error('Unknown kwave_engine "%s"', cfg.kwave_engine);
end

rf_data   = zeros(total_elem, kgrid.Nt, 2, num_angles, 'single');
ref_keys  = cell(2, num_angles);
if ~isempty(cfg.colab_import)
    % Channel data computed by the Colab GPU worker (phantom - reference, per
    % element). h5read returns MATLAB order: 128 x Nt x 2 x angles.
    rf_data = single(h5read(cfg.colab_import, '/rf_data'));
    assert(isequal(size(rf_data, 1:4), [total_elem, kgrid.Nt, 2, num_angles]), ...
        'Colab data size %s does not match this setup %s', mat2str(size(rf_data, 1:4)), ...
        mat2str([total_elem, kgrid.Nt, 2, num_angles]));
    ref_keys = repmat({h5readatt(cfg.colab_import, '/', 'ref_group')}, 2, num_angles);
    fprintf('Loaded Colab channel data: %s\n', cfg.colab_import);
end
t_sim = tic;
for a = 1:num_angles * isempty(cfg.colab_import)    % zero iterations when importing
    shifts = shifts_all(:, a);

    src_cell = cell(1, 2);
    for p = 1:2
        sig = zeros(total_elem, kgrid.Nt, 'single');
        tx_idx = (p-1)*num_elem_per_probe + (1:num_elem_per_probe);
        for k = 1:nT
            L = min(numel(base), kgrid.Nt - shifts(k));
            sig(tx_idx(k), shifts(k) + (1:L)) = source_amp * tx_apod(k) * base(1:L);
        end
        src_cell{p} = karray.getDistributedSourceSignal(kgrid, sig);
    end

    % Phantom run every time; reference run reused from ref_cache_dir when
    % every input is byte-identical (see cached_reference_run.m). Subtraction
    % happens on per-element data: combineSensorData is linear.
    clean = cell(1, 2); hit = false(1, 2); key_a = cell(1, 2);
    if cfg.use_parpool
        if isempty(gcp('nocreate')), parpool('local', 2); end
        parfor p = 1:2
            src = struct('p_mask', p_mask, 'p', src_cell{p});
            ph  = single(karray.combineSensorData(kgrid, run_kwave(medium, src)));
            [rf_ref, hit(p), key_a{p}] = cached_reference_run(kgrid, medium_ref, src, sensor, ...
                                                    input_args, karray, ref_cache_dir, engine);
            clean{p} = ph - rf_ref;
        end
    else
        for p = 1:2
            src = struct('p_mask', p_mask, 'p', src_cell{p});
            ph  = single(karray.combineSensorData(kgrid, run_kwave(medium, src)));
            [rf_ref, hit(p), key_a{p}] = cached_reference_run(kgrid, medium_ref, src, sensor, ...
                                                    input_args, karray, ref_cache_dir, engine);
            clean{p} = ph - rf_ref;
        end
    end
    for p = 1:2
        rf_data(:, :, p, a) = clean{p};
        ref_keys{p, a} = key_a{p};               % raw phantom data = rf_data + cached reference
    end
    n_ref_hits = n_ref_hits + nnz(hit);
    fprintf('Angle %d/%d (%.1f deg) done, elapsed %.1f min, reference cache hits %d/2\n', ...
            a, num_angles, rad2deg(steer_angles(a)), toc(t_sim)/60, nnz(hit));
end

if isfinite(cfg.snr_db)
    for p = 1:2, for a = 1:num_angles
        rf_data(:,:,p,a) = addNoise(rf_data(:,:,p,a), cfg.snr_db, 'peak');
    end, end
end

%% 7. RECONSTRUCTION (IQ DAS per path, CoMTUS, element-wise F-DMAS,
%     coverage normalisation, TGC) -- see comtus_reconstruct.m
geom = struct('elem_pos', elem_pos, 'elem_probe', elem_probe, ...
              'probe_centers', probe_centers, 'probe_tilts', probe_tilts, ...
              'aperture', aperture, 'steer_angles', steer_angles, ...
              'tx_offset', tx_offset, 't_peak', t_peak, 'dt', kgrid.dt);
% TGC matched to the medium: one-way amplitude attenuation alpha(f0) in Np/m
alpha_np = medium.alpha_coeff * (f0/1e6)^medium.alpha_power / 8.686 * 100;
R = comtus_reconstruct(rf_data, geom, cfg, y_img_vec, z_img_vec, x_skin, alpha_np);
b_T1R1 = R.b_T1R1; b_T2R2 = R.b_T2R2; b_incoh = R.b_incoh;
b_comtus = R.b_comtus; b_fdmas = R.b_fdmas; sub_iq = R.sub_iq;

gt_img = interp2(Y_grid, Z_grid, double(gt_mask), Y_img, Z_img, 'nearest', 0);
sub_rf = real(sub_iq);          % kept for backward compatibility with v4 files

%% 8. VISUALISE & SAVE
if isempty(cfg.out_file)
    base_name = sprintf('comtus_dvt_sample001_%s', cfg.tag);
    if strcmpi(cfg.phantom, 'points'), base_name = sprintf('psf_points_%s', cfg.tag); end
    mat_out = fullfile(out_dir, [base_name '.mat']);
else
    mat_out = cfg.out_file;
end
[out_folder, out_stem] = fileparts(mat_out);
png_out = fullfile(out_folder, [out_stem '.png']);
if cfg.make_figure
    fig = plot_comtus_panels(R, gt_img, y_img_vec, z_img_vec, geom, x_skin, strcmpi(cfg.phantom, 'dvt'));
    exportgraphics(fig, png_out, 'Resolution', 150);
end
% Write to a temporary file first so an interrupted run never leaves a
% half-written .mat that a batch run would mistake for a finished sample.
tmp_out = [mat_out '.part'];
save(tmp_out, 'b_T1R1', 'b_T2R2', 'b_incoh', 'b_comtus', 'b_fdmas', 'sub_iq', 'sub_rf', ...
     'rf_data', 'ref_keys', 'geom', 'cfg', 'gt_img', 'probe_centers', 'probe_tilts', ...
     'y_img_vec', 'z_img_vec', 'x_skin', 'alpha_np', '-v7.3');
movefile(tmp_out, mat_out, 'f');
if cfg.make_figure
    fprintf('Done! Saved:\n  %s\n  %s\n', mat_out, png_out);
else
    fprintf('Done! Saved:\n  %s\n', mat_out);
end

function n = nextGood(n)
% Smallest integer >= n whose prime factors are all in {2,3,5}
while max(factor(n)) > 5, n = n + 1; end
end

function t = chord_for_area_fraction(f)
% Normalised chord position t (in units of radius) such that the circular
% segment {u > t*r} covers fraction f of the disc area. f = 0 -> t = 1 (no
% clot), f = 1 -> t = -1 (whole lumen).
f = min(max(f, 0), 1);
seg = @(t) (acos(t) - t .* sqrt(1 - t.^2)) / pi;   % decreasing from 1 (t=-1) to 0 (t=1)
lo = -1; hi = 1;
for it = 1:60
    mid = 0.5 * (lo + hi);
    if seg(mid) > f, lo = mid; else, hi = mid; end
end
t = 0.5 * (lo + hi);
end
