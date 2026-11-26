function [out, info] = dh_datasets(op, varargin)
%DH_DATASETS Bundled test images, cross-validation folds and LR-HR galleries.
%
%   root  = dh_datasets('root')                 repository root
%   p     = dh_datasets('path', name)            path of a bundled test image
%   im    = dh_datasets('load', name)            grayscale double image
%   F     = dh_datasets('folds')                 struct of folds A..D (natural images)
%   names = dh_datasets('natural') / ('synthetic') / ('all')
%   names = dh_datasets('extended')               ten further images (data/test_images/extended),
%                                                 never used for training (docs/13_effect_gallery.md)
%   f     = dh_datasets('fold_of', name)          'A'..'D' or 'S' (synthetic and extended)
%   names = dh_datasets('training_for', fold)     gallery images allowed for a fold
%   [pairs, info] = dh_datasets('gallery', names, n_pairs, patch, seed, degradation, min_std)
%
%   The gallery draws HR patches round robin over the images with the portable
%   RNG (same positions as python datasets.gallery) and skips nearly flat
%   patches (std < min_std).  The gallery of a test image never contains it.
info = [];
switch op
    case 'root'
        out = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    case 'path'
        if any(strcmp(dh_datasets('extended'), varargin{1}))
            out = fullfile(dh_datasets('root'), 'data', 'test_images', 'extended', [varargin{1} '.png']);
        else
            out = fullfile(dh_datasets('root'), 'data', 'test_images', [varargin{1} '.png']);
        end
    case 'load'
        out = dh_image_utils('load', dh_datasets('path', varargin{1}));
    case 'folds'
        out = struct('A', {{'camera', 'brick', 'rocket', 'hubble'}}, ...
                     'B', {{'astronaut', 'grass', 'text', 'retina'}}, ...
                     'C', {{'chelsea', 'gravel', 'coins'}}, ...
                     'D', {{'coffee', 'ihc', 'horse'}});
    case 'natural'
        F = dh_datasets('folds');
        out = [F.A, F.B, F.C, F.D];
    case 'synthetic'
        out = {'zoneplate', 'siemens'};
    case 'all'
        out = [dh_datasets('natural'), dh_datasets('synthetic')];
    case 'extended'
        out = {'cell', 'clock', 'slanted_edge', 'gratings', 'dead_leaves', 'fractal_noise', ...
               'checkerboard', 'phantom', 'blobs', 'document'};
    case 'fold_of'
        F = dh_datasets('folds');
        out = 'S';
        for f = {'A', 'B', 'C', 'D'}
            if any(strcmp(F.(f{1}), varargin{1}))
                out = f{1};
            end
        end
    case 'training_for'
        fold = varargin{1};
        F = dh_datasets('folds');
        out = {};
        for f = {'A', 'B', 'C', 'D'}
            if ~strcmp(f{1}, fold)
                out = [out, F.(f{1})]; %#ok<AGROW>
            end
        end
    case 'gallery'
        names = varargin{1};
        n_pairs = varargin{2};
        patch = 128; seed = 7; degradation = 'bicubic'; min_std = 4;
        if numel(varargin) >= 3, patch = varargin{3}; end
        if numel(varargin) >= 4, seed = varargin{4}; end
        if numel(varargin) >= 5, degradation = varargin{5}; end
        if numel(varargin) >= 6, min_std = varargin{6}; end
        rng = DhRng(seed);
        images = cellfun(@(n) dh_datasets('load', n), names, 'UniformOutput', false);
        pairs = {};
        info = zeros(0, 3);   % [image index, r0, c0] of every patch
        j = 0;
        attempts = 0;
        while numel(pairs) < n_pairs
            k = mod(j, numel(images)) + 1;
            im = images{k};
            [R, C] = size(im);
            u = rng.uniform(2);
            r0 = floor(u(1) * (R - patch + 1));
            c0 = floor(u(2) * (C - patch + 1));
            r0 = 2 * floor(r0 / 2);
            c0 = 2 * floor(c0 / 2);
            hr = im(r0+1:r0+patch, c0+1:c0+patch);
            attempts = attempts + 1;
            if std(hr(:), 1) < min_std && attempts < 50 * n_pairs
                j = j + 1;
                continue;
            end
            pairs{end + 1} = {dh_image_utils('degrade', hr, degradation), hr}; %#ok<AGROW>
            info(end + 1, :) = [k, r0, c0]; %#ok<AGROW>
            j = j + 1;
        end
        out = pairs;
    otherwise
        error('dh_datasets:op', 'unknown operation %s', op);
end
end
