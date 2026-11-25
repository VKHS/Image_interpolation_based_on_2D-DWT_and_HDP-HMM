function X = dh_idwt2(LL, LH, HL, HH, h, mode)
%DH_IDWT2 Inverse of DH_DWT2 (transpose operator). Empty detail bands count as zero.
if nargin < 6, mode = 'symmetric'; end
g = dh_filters('qmf', h);
R = 2 * size(LL, 1);
C = 2 * size(LL, 2);
Ahr = dh_analysis_matrix(h, R, mode);
Agr = dh_analysis_matrix(g, R, mode);
Ahc = dh_analysis_matrix(h, C, mode);
Agc = dh_analysis_matrix(g, C, mode);
low = Ahr' * LL;
high = zeros(size(low));
if ~isempty(LH), low = low + Agr' * LH; end
if ~isempty(HL), high = high + Ahr' * HL; end
if ~isempty(HH), high = high + Agr' * HH; end
X = low * Ahc + high * Agc;
end
