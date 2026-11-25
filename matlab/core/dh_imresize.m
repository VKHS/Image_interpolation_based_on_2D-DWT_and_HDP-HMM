function Y = dh_imresize(X, scale, method, antialias)
%DH_IMRESIZE Toolbox-free imresize (separable resampling matrices).
if nargin < 3, method = 'bicubic'; end
if nargin < 4, antialias = true; end
X = double(X);
[R, C] = size(X);
Wr = dh_resize_matrix(R, ceil(R * scale), scale, method, antialias);
Wc = dh_resize_matrix(C, ceil(C * scale), scale, method, antialias);
Y = Wr * X * Wc';
end
