function [Y, parts] = dh_interpolate(model, X, Y_true)
%DH_INTERPOLATE 2x interpolation of the LR image X with a trained model.
%   Y = dh_interpolate(model, X) returns the HR estimate (double, not rounded);
%   use dh_image_utils('uint8range', Y) for an 8-bit image.
%   Steps (Fig. 3 lower part / Fig. 9): 3-level 2D-DWT of X with the learned
%   filter bank -> trans-band computation of LH1, HL1, HH1 -> inter-scale
%   gains -> LH0, HL0, HH0 -> inverse 2D-DWT of (LL0 = 2X, LH0, HL0, HH0).
if nargin < 3, Y_true = []; end
X = double(X);
[bands, gains, shapes] = dh_predict_details(X, model.h, model.interscale, Y_true);
Y = dh_idwt2(2 * X, bands{1}, bands{2}, bands{3}, model.h, model.interscale.cfg.mode);
parts = struct('bands', {bands}, 'gains', {gains}, 'shapes', {shapes});
end
