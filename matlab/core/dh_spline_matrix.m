function S = dh_spline_matrix(n, alignment)
%DH_SPLINE_MATRIX (2n x n) not-a-knot cubic spline evaluated at the level-0 positions.
%   centered: u_p = p/2 - 1/4 ;  grid: u_p = p/2   (p = 0..2n-1)
if nargin < 2, alignment = 'centered'; end
persistent cache
if isempty(cache)
    cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
end
key = sprintf('%d_%s', n, alignment);
if isKey(cache, key)
    S = cache(key);
    return;
end
p = 0:2*n-1;
switch alignment
    case 'centered'
        u = p / 2 - 0.25;
    case 'grid'
        u = p / 2;
    otherwise
        error('dh_spline_matrix:alignment', 'unknown alignment %s', alignment);
end
% spline(x, Y, u) treats the last dimension of Y as the x direction: row i of
% eye(n) is the cardinal function of sample i.
S = spline(0:n-1, eye(n), u)';
cache(key) = S;
end
