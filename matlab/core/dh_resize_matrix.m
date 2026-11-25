function W = dh_resize_matrix(in_len, out_len, scale, method, antialias)
%DH_RESIZE_MATRIX (out_len x in_len) resampling matrix of MATLAB imresize.
%   Same kernels, coordinate mapping, antialiasing and symmetric border folding
%   as imresize, so no Image Processing Toolbox is needed:
%       imresize(X, s, method) == W_r * X * W_c'
%   method: 'nearest' | 'bilinear' | 'bicubic' | 'lanczos3'
if nargin < 4, method = 'bicubic'; end
if nargin < 5, antialias = true; end
switch method
    case 'nearest'
        kernel = @(x) double((x >= -0.5) & (x < 0.5)); width = 1; antialias = false;
    case 'bilinear'
        kernel = @(x) (x + 1) .* ((x >= -1) & (x < 0)) + (1 - x) .* ((x >= 0) & (x <= 1)); width = 2;
    case 'bicubic'
        kernel = @cubic; width = 4;
    case 'lanczos3'
        kernel = @lanczos3; width = 6;
    otherwise
        error('dh_resize_matrix:method', 'unknown method %s', method);
end
if scale < 1 && antialias
    h = @(x) scale * kernel(scale * x);
    width = width / scale;
else
    h = kernel;
end
x = (1:out_len)';
u = x / scale + 0.5 * (1 - 1 / scale);
left = floor(u - width / 2);
P = ceil(width) + 2;
ind = left + (0:P-1);
w = h(u - ind);
w = w ./ sum(w, 2);
aux = [1:in_len, in_len:-1:1];
ind = aux(mod(ind - 1, numel(aux)) + 1);
ind = reshape(ind, out_len, P);
rows = repmat((1:out_len)', 1, P);
W = accumarray([rows(:), ind(:)], w(:), [out_len, in_len]);
end

function f = cubic(x)
ax = abs(x);
ax2 = ax .^ 2;
ax3 = ax2 .* ax;
f = (1.5 * ax3 - 2.5 * ax2 + 1) .* (ax <= 1) + ...
    (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) .* ((ax > 1) & (ax <= 2));
end

function f = lanczos3(x)
f = (3 * sin(pi * x) .* sin(pi * x / 3) + eps) ./ ((pi ^ 2 * x .^ 2 / 3) + eps);
f = f .* (abs(x) < 3);
end
