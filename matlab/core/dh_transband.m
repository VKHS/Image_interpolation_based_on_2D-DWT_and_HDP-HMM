function T = dh_transband(B, orientation, mode, alignment)
%DH_TRANSBAND Trans-band computation: carry a level-1 sub-band to level-0 size.
%   T = dh_transband(B, orientation, mode, alignment)
%   orientation: 'LH' | 'HL' | 'HH'
%   mode       : 'paper'  - spline along the edge, curvature-preserving curve
%                           fitting (CPCF) across the edge, HH spline in both
%                           directions (Sect. 2-E)                  [default]
%                'spline' - cubic spline in both directions (ablation)
%   alignment  : 'centered' - level-0 sample p at level-1 coordinate p/2 - 1/4  [default]
%                'grid'     - parents copied to even positions (Fig. 8 literal)
%   LH: row-wise spline (along horizontal edges) then column-wise CPCF.
%   HL: column-wise spline then row-wise CPCF.
if nargin < 3 || isempty(mode), mode = 'paper'; end
if nargin < 4 || isempty(alignment), alignment = 'centered'; end
if strcmp(mode, 'spline') || strcmp(orientation, 'HH')
    T = spline_expand(spline_expand(B, 2, alignment), 1, alignment);
    return;
end
switch orientation
    case 'LH'
        T = dh_cpcf_expand(spline_expand(B, 2, alignment), 1, alignment);
    case 'HL'
        T = dh_cpcf_expand(spline_expand(B, 1, alignment), 2, alignment);
    otherwise
        error('dh_transband:orientation', 'unknown orientation %s', orientation);
end
end

function Y = spline_expand(V, dim, alignment)
if dim == 1
    Y = dh_spline_matrix(size(V, 1), alignment) * V;
else
    Y = V * dh_spline_matrix(size(V, 2), alignment)';
end
end
