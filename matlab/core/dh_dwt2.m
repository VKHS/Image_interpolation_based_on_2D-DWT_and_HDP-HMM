function [LL, LH, HL, HH] = dh_dwt2(X, h, mode)
%DH_DWT2 One-level separable 2D-DWT with the filter bank (h, qmf(h)).
%   LH = A_g X A_h'  (low-pass row-wise, high-pass column-wise: horizontal edges)
%   HL = A_h X A_g'  (high-pass row-wise: vertical edges),  HH = A_g X A_g'.
if nargin < 3, mode = 'symmetric'; end
X = double(X);
g = dh_filters('qmf', h);
[R, C] = size(X);
Ahr = dh_analysis_matrix(h, R, mode);
Agr = dh_analysis_matrix(g, R, mode);
Ahc = dh_analysis_matrix(h, C, mode);
Agc = dh_analysis_matrix(g, C, mode);
XL = X * Ahc';
XH = X * Agc';
LL = Ahr * XL;
LH = Agr * XL;
HL = Ahr * XH;
HH = Agr * XH;
end
