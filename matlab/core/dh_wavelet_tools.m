function varargout = dh_wavelet_tools(op, varargin)
%DH_WAVELET_TOOLS Wavelet and coefficient-design side examples
%   (mirror of python dwt_hdphmm/examples/wavelets.py and examples/effects.py).
%
%   [t, phi, psi] = dh_wavelet_tools('cascade', h, n_iter)   scaling function and wavelet
%                     x_{i+1} = (x_i up 2) * h; psi starts from g = QMF(h) at the coarsest scale
%   s         = dh_wavelet_tools('zero_order', h)            log-log slope of |H(pi - eps)| at small
%                                                            eps = number of vanishing moments
%   [d, w]    = dh_wavelet_tools('wzp_kernel', h)            WZP weights sqrt(2) h[t] at LR offsets
%                                                            d_t = t/2 - (L - 1)/4
%   y         = dh_wavelet_tools('keys', x, a)               Keys cubic kernel (a = -0.5)
%   y         = dh_wavelet_tools('lanczos', x, a)            Lanczos kernel (a = 3)
%   h         = dh_wavelet_tools('design', a)                symmetric 16-tap filter whose amplitude at
%                                                            pi k / 8 is sqrt(2) a(k+1), k = 0..7
%   [w, T, A] = dh_wavelet_tools('bank', h, n)               distortion T(w) and alias |A(w)| of the
%                                                            two-channel bank (h, QMF(h)) on [0, pi]
%   [e0, e1, emax] = dh_wavelet_tools('ramp_error', interp, n, slope)
%                     error of interp (LR -> 2x HR) on a ramp of 'slope' grey levels per HR pixel,
%                     mean on even / odd output columns and max |error| (borders excluded)
%   g         = dh_wavelet_tools('noise_gain', interp, n, seed)
%                     output variance for unit-variance white LR noise (DhRng normals, row-major)
switch op
    case 'cascade'
        h = varargin{1}(:)';
        n_iter = 8;
        if numel(varargin) >= 2, n_iter = varargin{2}; end
        phi = h;
        psi = dh_filters('qmf', h);
        for i = 1:n_iter - 1
            phi = conv(up2(phi), h);
            psi = conv(up2(psi), h);
        end
        s = 2 ^ (n_iter / 2);
        varargout{1} = (0:numel(phi) - 1) / 2 ^ n_iter;
        varargout{2} = phi * s;
        varargout{3} = psi * s;
    case 'zero_order'
        h = varargin{1}(:);
        e = logspace(-3, 0, 90)';
        k = 0:numel(h) - 1;
        Hm = abs(exp(-1i * (pi - e) * k) * h) / sqrt(2);
        idx = find(Hm > 1e-13, 12);                % smallest usable eps (above round-off)
        p = polyfit(log(e(idx)), log(Hm(idx)), 1);
        varargout{1} = p(1);
    case 'wzp_kernel'
        h = varargin{1}(:)';
        L = numel(h);
        varargout{1} = (0:L - 1) / 2 - (L - 1) / 4;
        varargout{2} = sqrt(2) * h;
    case 'keys'
        x = abs(double(varargin{1}));
        a = -0.5;
        if numel(varargin) >= 2, a = varargin{2}; end
        y = ((a + 2) * x .^ 3 - (a + 3) * x .^ 2 + 1) .* (x <= 1) + ...
            (a * x .^ 3 - 5 * a * x .^ 2 + 8 * a * x - 4 * a) .* (x > 1 & x < 2);
        varargout{1} = y;
    case 'lanczos'
        x = double(varargin{1});
        a = 3;
        if numel(varargin) >= 2, a = varargin{2}; end
        varargout{1} = sinc_(x) .* sinc_(x / a) .* (abs(x) < a);
    case 'design'
        a = varargin{1}(:)';
        varargout{1} = dh_filters('full', dh_filters('half', sqrt(2) * a));
    case 'bank'
        h = varargin{1}(:);
        n = 1024;
        if numel(varargin) >= 2, n = varargin{2}; end
        g = dh_filters('qmf', h')';
        w = linspace(0, pi, n)';
        k = 0:numel(h) - 1;
        E = exp(-1i * w * k);
        Ep = exp(-1i * (w + pi) * k);
        H = E * h; G = E * g; Hp = Ep * h; Gp = Ep * g;
        varargout{1} = w;
        varargout{2} = 0.5 * (abs(H) .^ 2 + abs(G) .^ 2);
        varargout{3} = 0.5 * abs(H .* conj(Hp) + G .* conj(Gp));
    case 'ramp_error'
        interp = varargin{1};
        n = 128; slope = 1; margin = 24;
        if numel(varargin) >= 2, n = varargin{2}; end
        if numel(varargin) >= 3, slope = varargin{3}; end
        hr = repmat(slope * (0:n - 1), n, 1);
        out = interp(dh_image_utils('degrade', hr, 'bicubic', false));
        e = out(n / 2 + 1, margin + 1:n - margin) - hr(n / 2 + 1, margin + 1:n - margin);
        varargout{1} = mean(e(1:2:end));
        varargout{2} = mean(e(2:2:end));
        varargout{3} = max(abs(e));
    case 'noise_gain'
        interp = varargin{1};
        n = 256; seed = 2022; margin = 32;
        if numel(varargin) >= 2, n = varargin{2}; end
        if numel(varargin) >= 3, seed = varargin{3}; end
        rng = DhRng(seed);
        z = reshape(rng.normal(n * n), n, n)';      % row-major, as numpy's reshape
        out = interp(z);
        out = out(margin + 1:end - margin, margin + 1:end - margin);
        varargout{1} = var(out(:), 1);
    otherwise
        error('dh_wavelet_tools:op', 'unknown operation %s', op);
end
end

function z = up2(x)
z = zeros(1, 2 * numel(x));
z(1:2:end) = x;
end

function y = sinc_(x)
y = ones(size(x));
nz = x ~= 0;
y(nz) = sin(pi * x(nz)) ./ (pi * x(nz));
end
