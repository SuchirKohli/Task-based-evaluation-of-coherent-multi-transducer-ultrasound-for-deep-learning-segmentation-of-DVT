function colab_export_sample(cfg, kgrid, medium, medium_ref, karray, p_mask, base, ...
                             shifts_all, tx_apod, source_amp, nT, num_angles, pml_size, elem_pos, probe_tilts)
%COLAB_EXPORT_SAMPLE  Write one sample's k-Wave inputs for colab/kwave_colab_worker.py.
%
% Called by simulate_comtus_dvt_v5.m when cfg.colab_export is set. Writes, under
% cfg.colab_export:
%   samples/<name>.mat          this sample's medium (sound speed, density) and the
%                               keys of the two shared files below      (~2-4 MB)
%   geometry/geom_<key>.mat     grid, probe source/sensor maps (S, W), pulse and
%                               transmit delays: shared by every sample with the same
%                               pose, grid and pulse                     (written once)
%   refmedia/ref_<key>.mat      reference medium (couplant + skin + fat): shared by
%                               every sample with the same pose and fat thickness
%
% kWaveArray's off-grid source and sensor weights are linear maps, exported as
%   source.p          = S * sig       S: n_mask x 128
%   element channels  = W * sensor_p  W: 128 x n_mask
% so the worker needs only a plain binary-mask kspaceFirstOrder2D call.
% The keys are MD5 digests of every input that determines the file's content.

root = cfg.colab_export;
for sub = {'samples', 'geometry', 'refmedia'}
    if ~exist(fullfile(root, sub{1}), 'dir'), mkdir(fullfile(root, sub{1})); end
end
if isempty(cfg.out_file)
    name = sprintf('comtus_dvt_sample001_%s', cfg.tag);
else
    [~, name] = fileparts(cfg.out_file);
end

% ---- shared probe geometry ----
elem_pts = cellfun(@(el) [el.start_point(:); el.end_point(:)], karray.elements, 'UniformOutput', false);
geom_key = md5_of({kgrid.Nx, kgrid.Ny, kgrid.dx, kgrid.dy, kgrid.dt, kgrid.Nt, pml_size, ...
                   elem_pts, double(elem_pos), double(probe_tilts), double(base), shifts_all, ...
                   double(tx_apod), source_amp});
gfile = fullfile(root, 'geometry', ['geom_' geom_key '.mat']);
if ~exist(gfile, 'file')
    G = struct();
    G.Nx = kgrid.Nx; G.Ny = kgrid.Ny; G.dx = kgrid.dx; G.dy = kgrid.dy;
    G.dt = kgrid.dt; G.Nt = kgrid.Nt; G.pml_size = pml_size;
    G.mask = uint8(p_mask);
    total_elem = karray.number_elements;
    evalc('G.S = single(karray.getDistributedSourceSignal(kgrid, eye(total_elem)));');   % n_mask x 128
    G.W = single(karray.combineSensorData(kgrid, eye(nnz(p_mask))));                   % 128 x n_mask
    G.base = single(base(:).'); G.shifts = shifts_all; G.tx_apod = double(tx_apod(:));
    G.source_amp = source_amp; G.n_elem_per_probe = nT; G.num_angles = num_angles;
    G.geom_key = geom_key; %#ok<STRNU>
    save([gfile '.part'], '-struct', 'G', '-v7.3');
    movefile([gfile '.part'], gfile, 'f');
end

% ---- shared reference medium ----
c_ref   = single(expand(medium_ref.sound_speed, kgrid));
rho_ref = single(expand(medium_ref.density, kgrid));
ref_key = md5_of({geom_key, c_ref, rho_ref, medium_ref.alpha_coeff, medium_ref.alpha_power});
rfile = fullfile(root, 'refmedia', ['ref_' ref_key '.mat']);
if ~exist(rfile, 'file')
    R = struct('c', c_ref, 'rho', rho_ref, 'alpha_coeff', medium_ref.alpha_coeff, ...
               'alpha_power', medium_ref.alpha_power, 'geom_key', geom_key, 'ref_key', ref_key); %#ok<NASGU>
    save([rfile '.part'], '-struct', 'R', '-v7.3');
    movefile([rfile '.part'], rfile, 'f');
end

% ---- this sample ----
P = struct();
P.c = single(medium.sound_speed); P.rho = single(medium.density);
P.alpha_coeff = medium.alpha_coeff; P.alpha_power = medium.alpha_power;
P.geom_key = geom_key; P.ref_key = ref_key; P.name = name;
P.cfg_json = jsonencode(cfg); %#ok<STRNU>
sfile = fullfile(root, 'samples', [name '.mat']);
save([sfile '.part'], '-struct', 'P', '-v7.3');
movefile([sfile '.part'], sfile, 'f');
fprintf('Colab export: %s (geometry %s, reference %s)\n', sfile, geom_key(1:8), ref_key(1:8));
end

function m = expand(v, kgrid)
% Scalar medium properties (homogeneous reference mode) become full maps
if isscalar(v), m = v * ones(kgrid.Nx, kgrid.Ny); else, m = v; end
end
