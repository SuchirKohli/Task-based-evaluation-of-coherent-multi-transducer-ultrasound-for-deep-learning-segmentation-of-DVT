%% Unit test for cached_reference_run.m (tiny grid, runs in seconds)
%  Checks: (1) miss -> simulates + saves, (2) hit -> identical data, no run,
%  (3) cached data == a direct uncached k-Wave run, (4) any input change
%  (medium value, source timing) -> new key -> re-simulated.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
cache_dir = fullfile(tempdir, 'kwave_ref_cache_test');
if exist(cache_dir, 'dir'), rmdir(cache_dir, 's'); end

kgrid = kWaveGrid(96, 1e-4, 96, 1e-4); kgrid.makeTime(1540, 0.3, 8e-6);
ka = kWaveArray('BLITolerance', 0.05, 'UpsamplingRate', 10);
ka.addLineElement([-3e-3 -1e-3], [-3e-3 1e-3]);
ka.addLineElement([-3e-3  2e-3], [-3e-3 4e-3]);
med = struct('sound_speed', 1540*ones(96), 'density', 1050*ones(96));
med.density(60:96, :) = 950;                                % a layer -> real echo
sig = zeros(2, kgrid.Nt); sig(1, 1:numel(toneBurst(1/kgrid.dt, 3e6, 2))) = toneBurst(1/kgrid.dt, 3e6, 2);
src.p_mask = ka.getArrayBinaryMask(kgrid);
src.p = ka.getDistributedSourceSignal(kgrid, sig);
sen.mask = src.p_mask;
args = {'PMLInside', false, 'PMLSize', 10, 'DataCast', 'single', 'PlotSim', false};

[r1, c1, k1] = cached_reference_run(kgrid, med, src, sen, args, ka, cache_dir);
[r2, c2, k2] = cached_reference_run(kgrid, med, src, sen, args, ka, cache_dir);
direct = single(ka.combineSensorData(kgrid, kspaceFirstOrder2D(kgrid, med, src, sen, args{:})));
med2 = med; med2.density(70, 50) = 951;                     % one voxel changed
[~, c3, k3] = cached_reference_run(kgrid, med2, src, sen, args, ka, cache_dir);
src2 = src; src2.p = circshift(src.p, 1, 2);                % source shifted by one sample
[~, c4, k4] = cached_reference_run(kgrid, med, src2, sen, args, ka, cache_dir);

ok = [~c1, c2, isequal(r1, r2), max(abs(r1(:) - direct(:))) == 0, ...
      ~c3 && ~strcmp(k3, k1), ~c4 && ~strcmp(k4, k1), strcmp(k1, k2)];
names = {'first call simulates', 'second call is a cache hit', 'hit returns identical data', ...
         'cached == direct k-Wave run (bit-exact)', 'changed medium -> new key', ...
         'changed source -> new key', 'key is deterministic'};
for k = 1:numel(ok), fprintf('[%s] %s\n', ternary(ok(k)), names{k}); end
fprintf('cache files: %d (expected 3)\n', numel(dir(fullfile(cache_dir, 'ref_*.mat'))));
rmdir(cache_dir, 's');
assert(all(ok), 'Reference-cache test FAILED');
fprintf('All reference-cache tests passed.\n');

function s = ternary(b), if b, s = 'PASS'; else, s = 'FAIL'; end, end
