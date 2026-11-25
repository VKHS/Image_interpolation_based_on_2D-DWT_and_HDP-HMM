function s = dh_ssim(ref, test, peak)
%DH_SSIM Structural similarity (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5,
%   K = (0.01, 0.03), mean of the SSIM map over the 'valid' region.
if nargin < 3, peak = 255; end
x = double(ref);
y = double(test);
r = 5;
[gx, gy] = meshgrid(-r:r, -r:r);
w = exp(-(gx .^ 2 + gy .^ 2) / (2 * 1.5 ^ 2));
w = w / sum(w(:));
C1 = (0.01 * peak) ^ 2;
C2 = (0.03 * peak) ^ 2;
f = @(a) conv2(a, w, 'valid');
mx = f(x);
my = f(y);
sxx = f(x .* x) - mx .* mx;
syy = f(y .* y) - my .* my;
sxy = f(x .* y) - mx .* my;
m = ((2 * mx .* my + C1) .* (2 * sxy + C2)) ./ ((mx .^ 2 + my .^ 2 + C1) .* (sxx + syy + C2));
s = mean(m(:));
end
