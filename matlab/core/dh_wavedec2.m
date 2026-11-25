function dec = dh_wavedec2(X, h, levels, mode)
%DH_WAVEDEC2 Multi-level 2D-DWT.
%   dec.LL           coarsest approximation
%   dec.details{j} = {LH_j, HL_j, HH_j},  j = 1 (finest) .. levels
if nargin < 3, levels = 3; end
if nargin < 4, mode = 'symmetric'; end
A = double(X);
dec.details = cell(1, levels);
for j = 1:levels
    [A, LH, HL, HH] = dh_dwt2(A, h, mode);
    dec.details{j} = {LH, HL, HH};
end
dec.LL = A;
end
