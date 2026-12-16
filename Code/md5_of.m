function h = md5_of(x)
%MD5_OF  MD5 hex digest of any nesting of numeric/char/logical/cell/struct values.
%   Hashes the class, size and raw bytes of every element, so two inputs get the
%   same key only if they are byte-identical. (Same scheme as cached_reference_run.m.)
md = java.security.MessageDigest.getInstance('MD5');
feed(md, x);
h = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end

function feed(md, x)
md.update(uint8([class(x) '|' sprintf('%d,', size(x)) '|']));
if isnumeric(x) || islogical(x) || ischar(x)
    if islogical(x) || ischar(x), x = uint8(x); end
    if ~isreal(x), x = [real(x(:)); imag(x(:))]; end
    if ~isempty(x), md.update(typecast(x(:), 'uint8')); end
elseif isstring(x)
    md.update(uint8(char(strjoin(x, char(0)))));
elseif iscell(x)
    for k = 1:numel(x), feed(md, x{k}); end
elseif isstruct(x)
    f = sort(fieldnames(x));
    for k = 1:numel(f)
        md.update(uint8(f{k}));
        for e = 1:numel(x), feed(md, x(e).(f{k})); end
    end
else
    error('md5_of:unhashable', 'Cannot hash class %s', class(x));
end
end
