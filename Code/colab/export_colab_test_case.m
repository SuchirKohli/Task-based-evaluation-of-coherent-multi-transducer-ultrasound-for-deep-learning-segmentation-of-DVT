%% Export one k-Wave run for the Colab / k-wave-python GPU test
% The probes' off-grid (BLI) source and sensor weights are linear maps, so
% they are exported as two matrices instead of re-implementing kWaveArray in
% Python:
%   source.p      = S * sig        S: n_mask x 128   (getDistributedSourceSignal)
%   element data  = W * sensor_p   W: 128 x n_mask   (combineSensorData)
% Python then only needs a plain kspaceFirstOrder2D call with a binary mask.
%
% Test case: sample001 (default v5 cfg), probe 1 transmitting, 0 deg steering.
% Its MATLAB result is already stored as rf_data(:,:,1,3) in
% output/comtus_dvt_sample001_v5.mat (phantom run minus reference run).
% Output: colab/colab_test_case.mat (HDF5, ~25 MB)
here = fileparts(mfilename('fullpath')); code_dir = fileparts(here); root = fileparts(code_dir);
clear cfg; cfg = struct('setup_only', true);             % 5 angles, sample001 geometry and seed
run(fullfile(code_dir, 'simulate_comtus_dvt_v5.m'));

p_tx = 1; a = 3;                                          % probe 1, steer_deg(3) = 0 deg
source_amp = 1.0e6;
tx_delays = elem_local * sin(steer_angles(a)) / c0;
shifts    = round((tx_delays - min(tx_delays)) / kgrid.dt);
sig = zeros(total_elem, kgrid.Nt, 'single');
tx_idx = (p_tx-1)*num_elem_per_probe + (1:num_elem_per_probe);
for k = 1:nT
    L = min(numel(base), kgrid.Nt - shifts(k));
    sig(tx_idx(k), shifts(k) + (1:L)) = source_amp * tx_apod(k) * base(1:L);
end

mask = karray.getArrayBinaryMask(kgrid);
S = single(karray.getDistributedSourceSignal(kgrid, eye(total_elem)));        % n_mask x 128
W = single(karray.combineSensorData(kgrid, eye(nnz(mask))));                  % 128 x n_mask

% Check the linear maps against the normal kWaveArray calls
src_direct = karray.getDistributedSourceSignal(kgrid, sig);
fprintf('source map error (rel): %.2e\n', norm(double(S*sig) - double(src_direct), 'fro') / norm(double(src_direct), 'fro'));
X = randn(nnz(mask), 50);
fprintf('sensor map error (rel): %.2e\n', norm(double(W)*X - karray.combineSensorData(kgrid, X), 'fro') / norm(karray.combineSensorData(kgrid, X), 'fro'));

M = load(fullfile(root, 'output', 'comtus_dvt_sample001_v5.mat'), 'rf_data');
rf_matlab = M.rf_data(:, :, p_tx, a);                    % 128 x Nt, phantom - reference

Nx = kgrid.Nx; Ny = kgrid.Ny; dt = kgrid.dt; Nt = kgrid.Nt; %#ok<NASGU>
c_ph = single(medium.sound_speed); rho_ph = single(medium.density);         %#ok<NASGU>
c_ref = single(medium_ref.sound_speed); rho_ref = single(medium_ref.density); %#ok<NASGU>
alpha_coeff = medium.alpha_coeff; alpha_power = medium.alpha_power;          %#ok<NASGU>
mask = uint8(mask); %#ok<NASGU>
out = fullfile(here, 'colab_test_case.mat');
save(out, 'Nx', 'Ny', 'dx', 'dy', 'dt', 'Nt', 'pml_size', 'c_ph', 'rho_ph', 'c_ref', 'rho_ref', ...
     'alpha_coeff', 'alpha_power', 'mask', 'S', 'W', 'sig', 'rf_matlab', '-v7.3');
d = dir(out); fprintf('Wrote %s (%.1f MB)\n', out, d.bytes/1e6);
