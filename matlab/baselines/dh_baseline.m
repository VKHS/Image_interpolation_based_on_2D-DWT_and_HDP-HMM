function Y = dh_baseline(name, X)
%DH_BASELINE Reference interpolators (2x).
%   'nearest' | 'bilinear' | 'bicubic' | 'lanczos3'   MATLAB-compatible imresize(X, 2, ...)
%   'wzp_db8'     wavelet zero padding, original (non-symmetric) Daub-8, periodic extension
%   'wzp_db8sym'  wavelet zero padding, symmetrised Daub-8 start filter (no learning)
switch name
    case {'nearest', 'bilinear', 'bicubic', 'lanczos3'}
        Y = dh_imresize(X, 2, name);
    case 'wzp_db8'
        Y = dh_wzp(X, dh_daubechies_filter(8), 'periodic');
    case 'wzp_db8sym'
        Y = dh_wzp(X, dh_filters('full', dh_filters('daub8')), 'symmetric');
    otherwise
        error('dh_baseline:name', 'unknown baseline %s', name);
end
end
