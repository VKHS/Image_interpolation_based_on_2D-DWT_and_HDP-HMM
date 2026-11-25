function pairs = dh_make_pairs(hr_images, degradation)
%DH_MAKE_PAIRS LR-HR pairs ("binary sets") from a cell array of HR images.
if nargin < 2, degradation = 'bicubic'; end
pairs = cell(1, numel(hr_images));
for i = 1:numel(hr_images)
    hr = double(hr_images{i});
    pairs{i} = {dh_image_utils('degrade', hr, degradation), hr};
end
end
