function p = dh_psnr(ref, test, peak, mask)
%DH_PSNR Peak signal-to-noise ratio 10 log10(peak^2 / MSE) (optional logical mask).
if nargin < 3 || isempty(peak), peak = 255; end
d = double(ref) - double(test);
if nargin >= 4 && ~isempty(mask)
    d = d(logical(mask));
end
e = mean(d(:) .^ 2);
if e == 0
    p = Inf;
else
    p = 10 * log10(peak ^ 2 / e);
end
end
