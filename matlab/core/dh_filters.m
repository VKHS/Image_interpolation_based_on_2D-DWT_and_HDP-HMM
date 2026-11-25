function out = dh_filters(op, varargin)
%DH_FILTERS Symmetric filter-bank utilities (mirror of python filters.py).
%
%   D   = dh_filters('dct', M)         D(k,m) = 2 cos(pi k (m + 1/2) / M), A = D * c
%   A   = dh_filters('amp', c)         half filter -> amplitude samples A(pi k / M)
%   c   = dh_filters('half', A)        amplitude samples -> half filter
%   h   = dh_filters('full', c)        half filter -> symmetric filter [c(end:-1:1), c]
%   g   = dh_filters('qmf', h)         g[n] = (-1)^n h[L-1-n]
%   c   = dh_filters('daub8', M, N)    symmetrised Daub-8 start (default M = 8, N = 8)
%   G   = dh_filters('grid', c)        amplitude on the paper's 2M-point grid (DC at M+1)
%   h   = dh_filters('haar')
%   H   = dh_filters('freqz', h, n)    complex response on linspace(0, pi, n)
%
%   The half filter c = (c_0 .. c_{M-1}) lists the taps from the centre outwards;
%   all vectors are rows.
switch op
    case 'dct'
        M = varargin{1};
        [m, k] = meshgrid(0:M-1, 0:M-1);
        out = 2 * cos(pi * k .* (m + 0.5) / M);
    case 'amp'
        c = varargin{1}(:)';
        out = (dh_filters('dct', numel(c)) * c')';
    case 'half'
        A = varargin{1}(:)';
        out = (dh_filters('dct', numel(A)) \ A')';
    case 'full'
        c = varargin{1}(:)';
        out = [fliplr(c), c];
    case 'qmf'
        h = varargin{1}(:)';
        n = 0:numel(h)-1;
        out = ((-1) .^ n) .* fliplr(h);
    case 'daub8'
        M = 8; N = 8;
        if numel(varargin) >= 1, M = varargin{1}; end
        if numel(varargin) >= 2, N = varargin{2}; end
        w = pi * (0:M-1) / M;
        out = dh_filters('half', dh_daub_magnitude(w, N));
    case 'grid'
        c = varargin{1}(:)';
        M = numel(c);
        A = dh_filters('amp', c);
        out = zeros(1, 2 * M);
        out(M+1:end) = A;
        out(2:M) = fliplr(A(2:end));
        out(1) = 0;
    case 'haar'
        out = [1 1] / sqrt(2);
    case 'freqz'
        h = varargin{1}(:);
        n = varargin{2};
        w = linspace(0, pi, n)';
        out = exp(-1i * w * (0:numel(h)-1)) * h;
    otherwise
        error('dh_filters:op', 'unknown operation %s', op);
end
end
