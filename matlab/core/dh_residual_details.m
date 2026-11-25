function [LH, HL, HH] = dh_residual_details(X, Y, h, mode)
%DH_RESIDUAL_DETAILS True level-0 detail sub-bands left out by the LL path (wavelet zero padding).
if nargin < 4, mode = 'symmetric'; end
R = double(Y) - dh_wzp(X, h, mode);
[~, LH, HL, HH] = dh_dwt2(R, h, mode);
end
