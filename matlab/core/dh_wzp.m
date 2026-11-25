function Y = dh_wzp(X, h, mode)
%DH_WZP Wavelet zero padding: inverse DWT of (LL_0 = 2 X, zero details).
%   With sum(h) = sqrt(2) the LL band of an image is twice its down-sampled
%   version, hence the LR image enters as LL_0 = 2 * LR (Fig. 2 / Fig. 9).
if nargin < 3, mode = 'symmetric'; end
Y = dh_idwt2(2 * double(X), [], [], [], h, mode);
end
