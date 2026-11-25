function A = dh_analysis_matrix(f, n, mode)
%DH_ANALYSIS_MATRIX (n/2 x n) matrix of one analysis stage with filter f.
%   y(k) = sum_t f(t) * x_ext(2k + t - (L/2 - 1))   (0-based k, t)
%   The window of output k is centred at 2k + 1/2 (pixel-centre alignment).
%   mode: 'symmetric' (half-sample symmetric extension) or 'periodic'.
if nargin < 3, mode = 'symmetric'; end
persistent cache
if isempty(cache)
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
end
f = double(f(:))';
key = [sprintf('%d_%s_', n, mode), sprintf('%.17g,', f)];
if isKey(cache, key)
    A = cache(key);
    return;
end
if mod(n, 2)
    error('dh_analysis_matrix:odd', 'signal length must be even');
end
L = numel(f);
K = n / 2;
off = L / 2 - 1;
k = (0:K-1)';
t = 0:L-1;
idx = dh_extend_index(2 * k + t - off, n, mode);        % K x L, 0-based
rows = repmat((1:K)', 1, L);
vals = repmat(f, K, 1);
A = accumarray([rows(:), idx(:) + 1], vals(:), [K, n]);
if cache.Count > 256
    remove(cache, keys(cache));
end
cache(key) = A;
end
