function out = dh_image_utils(op, varargin)
%DH_IMAGE_UTILS Image helpers (mirror of python imageio_utils.py).
%
%   y = dh_image_utils('round', x)        MATLAB round (half away from zero) for x >= 0
%   y = dh_image_utils('uint8range', x)   clip to [0, 255] and round (kept as double)
%   y = dh_image_utils('luma', rgb)       ITU-R BT.601: 0.299 R + 0.587 G + 0.114 B
%   y = dh_image_utils('load', path)      grayscale double image in [0, 255]
%   y = dh_image_utils('crop', x, m)      centre crop to multiples of m
%   y = dh_image_utils('degrade', hr, method, quantize)
%         'bicubic' (default): imresize(HR, 0.5, 'bicubic') with antialiasing
%         'average'          : 2x2 block mean (Haar LL / 2)
switch op
    case 'round'
        out = floor(double(varargin{1}) + 0.5);
    case 'uint8range'
        out = floor(min(max(double(varargin{1}), 0), 255) + 0.5);
    case 'luma'
        rgb = double(varargin{1});
        out = 0.299 * rgb(:, :, 1) + 0.587 * rgb(:, :, 2) + 0.114 * rgb(:, :, 3);
    case 'load'
        im = imread(varargin{1});
        if islogical(im)            % a two-level 8-bit PNG (horse) is read as logical by Octave
            im = 255 * double(im);
        end
        if ndims(im) == 3
            im = floor(dh_image_utils('luma', im(:, :, 1:3)) + 0.5);
        end
        out = double(im);
    case 'crop'
        x = varargin{1};
        m = varargin{2};
        [R, C] = size(x);
        r = floor(R / m) * m;
        c = floor(C / m) * m;
        r0 = floor((R - r) / 2);
        c0 = floor((C - c) / 2);
        out = x(r0+1:r0+r, c0+1:c0+c, :);
    case 'degrade'
        hr = double(varargin{1});
        method = 'bicubic';
        quantize = true;
        if numel(varargin) >= 2 && ~isempty(varargin{2}), method = varargin{2}; end
        if numel(varargin) >= 3, quantize = varargin{3}; end
        if mod(size(hr, 1), 2) || mod(size(hr, 2), 2)
            error('dh_image_utils:size', 'HR dimensions must be even');
        end
        switch method
            case 'bicubic'
                lr = dh_imresize(hr, 0.5, 'bicubic');
            case 'average'
                lr = 0.25 * (hr(1:2:end, 1:2:end) + hr(2:2:end, 1:2:end) + ...
                             hr(1:2:end, 2:2:end) + hr(2:2:end, 2:2:end));
            otherwise
                error('dh_image_utils:degradation', 'unknown degradation %s', method);
        end
        if quantize
            lr = dh_image_utils('uint8range', lr);
        end
        out = lr;
    otherwise
        error('dh_image_utils:op', 'unknown operation %s', op);
end
end
