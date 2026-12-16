function R = comtus_reconstruct(rf_data, geom, cfg, y_img_vec, z_img_vec, x_skin, alpha_np)
%COMTUS_RECONSTRUCT  Channel data -> B-mode images for all v5 reconstruction modes.
%
%   R = comtus_reconstruct(rf_data, geom, cfg, y_img_vec, z_img_vec, x_skin, alpha_np)
%
%   Shared by simulate_comtus_dvt_v5.m and rebeamform_v5.m so that images can
%   be regenerated from saved channel data without re-running k-Wave.
%
%   alpha_np : one-way amplitude attenuation at f0 (Np/m), for TGC.
%   cfg.cov_floor : coverage-normalisation floor as a fraction of the max
%                   coverage (default 0.25; 0 disables normalisation).
%
%   Coverage normalisation: without it, brightness tracks how many Tx strips
%   and Rx elements reach a pixel, e.g. a patent vein lumen covered by all 4
%   paths looked as bright as tissue covered by 2 paths. Dividing by coverage
%   flattens that gain; the floor stops the v4 failure mode, where pixels
%   seen by only 1-2 elements were divided by ~0 and became bright arcs.

if ~isfield(cfg, 'cov_floor'), cfg.cov_floor = 0.25; end
[Y_img, Z_img] = meshgrid(y_img_vec, z_img_vec);

bf = comtus_beamform(rf_data, geom, Y_img, Z_img + x_skin, ...
                     struct('c_bf', cfg.c_bf, 'f_number', cfg.f_number, 'mode', 'iq'));

tgc = exp(2 * alpha_np * Z_img);           % round-trip amplitude attenuation
nrm = @(s, c) s ./ max(c, cfg.cov_floor * max(c(:)) + eps);
if cfg.cov_floor <= 0, nrm = @(s, c) s; end

w = [1 2; 2 1];                             % CoMTUS [T1R1 T1R2; T2R1 T2R2] weights
sub_n = complex(zeros(size(bf.sub)));
for i = 1:2
    for j = 1:2
        sub_n(:, :, i, j) = nrm(bf.sub(:, :, i, j), bf.cov(:, :, i, j)) .* tgc;
    end
end
num_c = zeros(size(Y_img)); den_c = zeros(size(Y_img));
for i = 1:2
    for j = 1:2
        num_c = num_c + w(i, j) * bf.sub(:, :, i, j);
        den_c = den_c + w(i, j) * bf.cov(:, :, i, j);
    end
end

R.env_T1R1   = abs(sub_n(:, :, 1, 1));
R.env_T2R2   = abs(sub_n(:, :, 2, 2));
R.env_incoh  = R.env_T1R1 + R.env_T2R2;
R.env_comtus = abs(nrm(num_c, den_c) .* tgc);
R.env_fdmas  = abs(nrm(bf.fdmas, bf.cov_dmas) .* tgc);

to_db = @(env) max(20*log10(env / (prctile(env(:), 99.6) + eps)), -45);
R.b_T1R1   = to_db(R.env_T1R1);
R.b_T2R2   = to_db(R.env_T2R2);
R.b_incoh  = to_db(R.env_incoh);
R.b_comtus = to_db(R.env_comtus);
R.b_fdmas  = to_db(R.env_fdmas);

R.sub_iq   = sub_n;                         % normalised + TGC complex sub-images
R.cov      = bf.cov;
R.cov_dmas = bf.cov_dmas;
end
