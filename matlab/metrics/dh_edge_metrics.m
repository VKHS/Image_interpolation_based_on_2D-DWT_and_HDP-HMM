function out = dh_edge_metrics(op, varargin)
%DH_EDGE_METRICS Sobel edge map and edge PSNR (EPSNR).
%
%   m = dh_edge_metrics('mask', im)                 Sobel gradient energy > 4 x its mean
%                                                   (MATLAB's automatic threshold, no thinning)
%   p = dh_edge_metrics('epsnr', ref, test)         PSNR on the edge pixels of ref
%   m = dh_edge_metrics('pool', mask)               2x2 OR-pooling onto the level-0 sub-band grid
%   p = dh_edge_metrics('subband', true_band, est_band, hr)
%                                                   sub-band EPSNR (Table 3 protocol)
switch op
    case 'mask'
        im = double(varargin{1});
        k = [1 2 1; 0 0 0; -1 -2 -1] / 8;
        p = im([1, 1:end, end], [1, 1:end, end]);     % replicate padding
        by = conv2(p, k, 'valid');
        bx = conv2(p, k', 'valid');
        b = bx .^ 2 + by .^ 2;
        out = b > 4 * mean(b(:));
    case 'epsnr'
        out = dh_psnr(varargin{1}, varargin{2}, 255, dh_edge_metrics('mask', varargin{1}));
    case 'pool'
        m = varargin{1};
        out = m(1:2:end, 1:2:end) | m(1:2:end, 2:2:end) | m(2:2:end, 1:2:end) | m(2:2:end, 2:2:end);
    case 'subband'
        mask = dh_edge_metrics('pool', dh_edge_metrics('mask', varargin{3}));
        out = dh_psnr(varargin{1}, varargin{2}, 255, mask);
    otherwise
        error('dh_edge_metrics:op', 'unknown operation %s', op);
end
end
