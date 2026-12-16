function [ref_elem, was_cached, key] = cached_reference_run(kgrid, medium_ref, source, sensor, input_args, karray, cache_dir, engine)
%CACHED_REFERENCE_RUN  k-Wave reference run, reused from disk when every input matches.
%
%   [ref_elem, was_cached, key] = cached_reference_run(kgrid, medium_ref, source, ...
%                                     sensor, input_args, karray, cache_dir)
%
%   Returns the reference run's per-ELEMENT channel data (karray.combineSensorData
%   output, [n_elem x Nt] single). combineSensorData is linear, so
%       combine(phantom) - combine(ref) == combine(phantom - ref)
%   and caching the 2 MB element data is as good as the ~80 MB grid-point data.
%
%   Cache key = MD5 over EVERYTHING that determines the run's output:
%     grid (Nx, Ny, dx, dy, dt, Nt), all medium_ref fields, the exact
%     distributed source signal and mask, the sensor mask, the k-Wave
%     input options, the k-Wave version, and the element geometry
%     (through combineSensorData). If any of these differ by one bit, the key
%     differs and the reference is re-simulated, so a stale or mismatched
%     reference can never be reused silently.
%
%   cache_dir = '' disables caching (always simulates, never writes).
%
%   engine (optional) = struct('name', 'matlab' | 'cpp', 'args', {...}).
%   'cpp' runs kspaceFirstOrder2DC with engine.args. The engine name is part
%   of the key, so references from different solvers are never mixed. The
%   'matlab' key is unchanged from before this option existed.

if nargin < 7, cache_dir = ''; end
if nargin < 8 || isempty(engine), engine = struct('name', 'matlab', 'args', {{}}); end

parts = { ...
    'kgrid', [kgrid.Nx, kgrid.Ny, kgrid.dx, kgrid.dy, kgrid.dt, kgrid.Nt], ...
    'medium', medium_ref, ...
    'src_mask', source.p_mask, 'src_p', source.p, ...
    'sensor_mask', sensor.mask, ...
    'args', input_args, ...
    'kwave', local_kwave_version(), ...
    'elements', local_array_signature(karray)};
if ~strcmp(engine.name, 'matlab'), parts = [parts, {'engine', engine.name}]; end
key = local_hash(parts);

was_cached = false;
if ~isempty(cache_dir)
    if ~exist(cache_dir, 'dir'), mkdir(cache_dir); end
    f = fullfile(cache_dir, ['ref_' key '.mat']);
    if exist(f, 'file')
        S = load(f, 'ref_elem', 'key');
        if strcmp(S.key, key)
            ref_elem = S.ref_elem;
            was_cached = true;
            return
        end
    end
end

if strcmp(engine.name, 'cpp')
    raw = kspaceFirstOrder2DC(kgrid, medium_ref, source, sensor, engine.args{:});
else
    raw = kspaceFirstOrder2D(kgrid, medium_ref, source, sensor, input_args{:});
end
ref_elem = single(karray.combineSensorData(kgrid, raw));

if ~isempty(cache_dir)
    tmp = [f '.tmp.mat'];                 % write-then-rename: no half-written cache files
    save(tmp, 'ref_elem', 'key', '-v7.3');
    movefile(tmp, f, 'f');
end
end

% -------------------------------------------------------------------------
function h = local_hash(x)
md = java.security.MessageDigest.getInstance('MD5');
local_feed(md, x);
h = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end

function local_feed(md, x)
% Feed class, size and raw bytes of x (recursing into cells/structs).
md.update(uint8([class(x) '|' sprintf('%d,', size(x)) '|']));
if isnumeric(x) || islogical(x) || ischar(x)
    if islogical(x) || ischar(x), x = uint8(x); end
    if ~isreal(x), x = [real(x(:)); imag(x(:))]; end
    if ~isempty(x), md.update(typecast(x(:), 'uint8')); end
elseif isstring(x)
    md.update(uint8(char(strjoin(x, char(0)))));
elseif iscell(x)
    for k = 1:numel(x), local_feed(md, x{k}); end
elseif isstruct(x)
    f = sort(fieldnames(x));
    for k = 1:numel(f)
        md.update(uint8(f{k}));
        for e = 1:numel(x), local_feed(md, x(e).(f{k})); end
    end
elseif isa(x, 'function_handle')
    md.update(uint8(func2str(x)));
else
    error('cached_reference_run:unhashable', 'Cannot hash class %s', class(x));
end
end

function v = local_kwave_version()
v = 'unknown';
try
    txt = fileread(fullfile(fileparts(which('kspaceFirstOrder2D')), 'Contents.m'));
    tok = regexp(txt, 'Version (\S+)', 'tokens', 'once');
    if ~isempty(tok), v = tok{1}; end
catch
end
end

function s = local_array_signature(karray)
% Element geometry, which (with the BLI settings) defines combineSensorData.
% BLITolerance / UpsamplingRate are private properties; they are covered
% indirectly because they change the distributed source signal (src_p).
s = {karray.number_elements};
for e = 1:karray.number_elements
    el = karray.elements{e};
    s{end+1} = [double(el.start_point(:)); double(el.end_point(:))]; %#ok<AGROW>
end
end
