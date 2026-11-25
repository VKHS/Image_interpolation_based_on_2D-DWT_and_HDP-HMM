function out = dh_cpcf_expand(V, dim, alignment)
%DH_CPCF_EXPAND Curvature-preserving curve fitting: 2x expansion along dimension dim.
%   On the gap [i, i+1] the fill is the quadratic through the end samples whose
%   second derivative is minmod(d_i, d_{i+1}), d_i = v_{i-1} - 2 v_i + v_{i+1}:
%       q(s) = v_i + s (v_{i+1} - v_i) + (kappa / 2) s (s - 1),  s in [0, 1].
%   Concave hill tops and convex tails keep their curvature; across an
%   inflection the fill is linear (no overshoot).  Mirror of python cpcf_expand.
if nargin < 2, dim = 1; end
if nargin < 3, alignment = 'centered'; end
if dim == 2
    V = V.';
end
n = size(V, 1);
% half-sample symmetric padding by two samples: Vp(j) = V(j - 2) (1-based)
Vp = [V(2, :); V(1, :); V; V(end, :); V(end-1, :)];
% second differences: d(i + 2) = d_i for i = -1..n (0-based sample index)
d = Vp(1:end-2, :) - 2 * Vp(2:end-1, :) + Vp(3:end, :);
out = zeros(2 * n, size(V, 2));
if strcmp(alignment, 'centered')
    out(2:2:end, :) = fill_gap((0:n-1)', 0.25);    % p = 2k+1: gap [k, k+1], s = 1/4
    out(1:2:end, :) = fill_gap((-1:n-2)', 0.75);   % p = 2k  : gap [k-1, k], s = 3/4
else
    out(1:2:end, :) = V;                           % parents inherited (grid alignment)
    i = (0:n-1)';
    v0 = Vp(i + 3, :);
    v1 = Vp(i + 4, :);
    kap = dh_minmod(d(i + 2, :), d(i + 3, :));
    out(2:2:end, :) = v0 + 0.5 * (v1 - v0) - 0.125 * kap;
end
if dim == 2
    out = out.';
end

    function q = fill_gap(i, s)
        v0 = Vp(i + 3, :);
        v1 = Vp(i + 4, :);
        kap = dh_minmod(d(i + 2, :), d(i + 3, :));
        q = v0 + s * (v1 - v0) + 0.5 * kap * s * (s - 1);
    end
end
