function out = comtus_beamform(rf_data, geom, Y_img, X_img, opts)
%COMTUS_BEAMFORM  Dual-probe plane-wave DAS / CoMTUS / F-DMAS beamformer (v5).
%
%   out = comtus_beamform(rf_data, geom, Y_img, X_img, opts)
%
%   rf_data : [n_elem x Nt x n_tx_probe x n_angle] real channel data
%             (k-Wave combineSensorData output, reference-subtracted).
%   geom    : struct with fields
%               elem_pos      [n_elem x 2]  element centres [x(depth), y]  (m)
%               elem_probe    [n_elem x 1]  probe index (1 or 2) of each element
%               probe_centers [2 x 2]       [x, y] of each probe centre    (m)
%               probe_tilts   [1 x 2]       probe tilt (rad)
%               aperture      scalar        probe aperture length          (m)
%               steer_angles  [1 x n_angle] plane-wave steering (rad)
%               tx_offset     [1 x n_angle] time at which the wavefront
%                                           leaves the probe centre (s)
%               t_peak        scalar        envelope-peak time of the emitted
%                                           pulse relative to its start (s),
%                                           incl. any k-Wave sample offset
%               dt            scalar        channel sampling interval (s)
%   Y_img, X_img : [nz x ny] pixel coordinates (lateral y, global depth x) (m)
%   opts    : struct with fields
%               c_bf          beamforming sound speed (m/s)
%               f_number      receive F-number (Hann apodisation)
%               mode          'iq'     (v5, default): analytic-signal DAS,
%                                       no apodisation normalisation,
%                                       transmit-insonification mask,
%                                       element-wise F-DMAS
%                             'legacy' (v4 behaviour): real-RF DAS with
%                                       per-pixel w_sum normalisation, no
%                                       transmit mask, no F-DMAS
%               tx_mask_taper fraction of the half-strip used as cosine taper
%
%   out.sub   : [nz x ny x 2 x 2] sub-images (i = Tx probe, j = Rx probe),
%               summed coherently over steering angles. Complex (analytic)
%               in 'iq' mode, real RF in 'legacy' mode.
%   out.fdmas : [nz x ny] complex element-wise F-DMAS image ('iq' mode only)
%   out.cov   : [nz x ny x 2 x 2] coverage = sum of (w_tx * receive apod) per
%               path, summed over angles ('iq' mode only). A coherent target of
%               amplitude a gives sub = a * cov, so sub./cov is a gain-flat image.
%   out.cov_dmas : [nz x ny] same for F-DMAS: sum over pairs of sqrt(w_m w_n)
%
%   Why analytic (IQ) beamforming: the two-way RF in image space oscillates
%   at 2*f0/c (~3.9 cycles/mm at 3 MHz). A 256-row image grid over 44 mm
%   samples only 2.9 cycles/mm, so beamforming real RF onto that grid and
%   calling hilbert() along z works on aliased data (the v4 blur/graininess).
%   Taking the Hilbert transform of each channel in TIME (where fs = 35-40 MHz
%   is ~12x oversampled) and beamforming the complex signal makes every
%   pixel value exact, independent of the image-grid spacing.

if nargin < 5, opts = struct(); end
if ~isfield(opts, 'c_bf'),          opts.c_bf = 1540;      end
if ~isfield(opts, 'f_number'),      opts.f_number = 0.75;  end
if ~isfield(opts, 'mode'),          opts.mode = 'iq';      end
if ~isfield(opts, 'tx_mask_taper'), opts.tx_mask_taper = 0.2; end

[n_elem, Nt, ~, n_ang] = size(rf_data);
[nz, ny] = size(Y_img);
t_axis   = (0:Nt-1) * geom.dt;
is_iq    = strcmpi(opts.mode, 'iq');

% ---- Precompute receive geometry (distance + F# apodisation) per element ----
dR_all   = zeros(nz, ny, n_elem);
apod_all = zeros(nz, ny, n_elem);
for h = 1:n_elem
    p      = geom.elem_probe(h);
    th     = geom.probe_tilts(p);
    n_rx   = [cos(th), sin(th)];
    t_rx   = [-sin(th), cos(th)];
    dx_h   = X_img - geom.elem_pos(h, 1);
    dy_h   = Y_img - geom.elem_pos(h, 2);
    dR_all(:, :, h) = sqrt(dx_h.^2 + dy_h.^2);
    z_loc  = dx_h * n_rx(1) + dy_h * n_rx(2);
    y_loc  = dx_h * t_rx(1) + dy_h * t_rx(2);
    half_ap = max(z_loc / (2 * opts.f_number), 1e-4);
    ratio   = abs(y_loc) ./ half_ap;
    apod_all(:, :, h) = (z_loc > 0) .* (ratio < 1) .* (0.5 * (1 + cos(pi * min(ratio, 1))));
end

if is_iq
    sub   = complex(zeros(nz, ny, 2, 2));
    fdmas = complex(zeros(nz, ny));
    cov   = zeros(nz, ny, 2, 2);
    cov_dmas = zeros(nz, ny);
else
    sub   = zeros(nz, ny, 2, 2);
end

for a = 1:n_ang
    alpha = geom.steer_angles(a);
    for i = 1:2                                   % transmitting probe
        th_tx = geom.probe_tilts(i) + alpha;
        d_tx  = [cos(th_tx), sin(th_tx)];         % plane-wave direction
        d_prp = [-sin(th_tx), cos(th_tx)];        % along the wavefront
        rx0   = X_img - geom.probe_centers(i, 1);
        ry0   = Y_img - geom.probe_centers(i, 2);
        dT    = rx0 * d_tx(1) + ry0 * d_tx(2);
        t0    = geom.tx_offset(a) + geom.t_peak;

        % Transmit-insonification mask: pixels outside the geometric strip
        % swept by the plane wave are only reached by edge waves, which
        % produce the long oblique streaks seen in v4.
        if is_iq
            u      = abs(rx0 * d_prp(1) + ry0 * d_prp(2));
            u_max  = 0.5 * geom.aperture * cos(alpha);
            u_tap  = (1 - opts.tx_mask_taper) * u_max;
            w_tx   = double(u <= u_tap) + ...
                     (u > u_tap & u < u_max) .* 0.5 .* (1 + cos(pi * (u - u_tap) / (u_max - u_tap)));
            w_tx   = w_tx .* (dT > 0);
            A = complex(zeros(nz, ny)); B = complex(zeros(nz, ny));
            sw = zeros(nz, ny); sww = zeros(nz, ny);   % sum sqrt(w), sum w (DMAS coverage)
        end

        ch_all = double(rf_data(:, :, i, a));
        if is_iq
            ch_all = hilbert(ch_all.').';         % analytic signal along TIME
        end

        for j = 1:2                               % receiving probe
            rx_idx = find(geom.elem_probe == j).';
            img_ij = zeros(nz, ny);
            if is_iq, img_ij = complex(img_ij); end
            w_sum  = zeros(nz, ny) + eps;
            for h = rx_idx
                ap  = apod_all(:, :, h);
                tof = (dT + dR_all(:, :, h)) / opts.c_bf + t0;
                s   = interp1(t_axis, ch_all(h, :), tof, 'linear', 0);
                img_ij = img_ij + ap .* s;
                w_sum  = w_sum  + ap;
                if is_iq
                    % Element-wise DMAS in the analytic domain:
                    %   u_h = sqrt(|w s|) e^{i angle(s)}
                    %   sum_{m<n} u_m u_n = ((sum u)^2 - sum u^2) / 2
                    % Products of analytic signals live only at +2*f0, so the
                    % DC term that F-DMAS must filter out never appears.
                    uh = sqrt(abs(ap .* s)) .* exp(1i * angle(s));
                    A  = A + uh;
                    B  = B + uh.^2;
                    sw  = sw + sqrt(ap);
                    sww = sww + ap;
                end
            end
            if is_iq
                sub(:, :, i, j) = sub(:, :, i, j) + w_tx .* img_ij;
                cov(:, :, i, j) = cov(:, :, i, j) + w_tx .* (w_sum - eps);
            else
                sub(:, :, i, j) = sub(:, :, i, j) + img_ij ./ w_sum;  % v4 behaviour
            end
        end
        if is_iq
            fdmas    = fdmas    + w_tx .* (A.^2 - B) / 2;
            cov_dmas = cov_dmas + w_tx .* (sw.^2 - sww) / 2;
        end
    end
end

out.sub = sub;
if is_iq
    out.fdmas = fdmas;
    out.cov = cov;
    out.cov_dmas = cov_dmas;
end
end
