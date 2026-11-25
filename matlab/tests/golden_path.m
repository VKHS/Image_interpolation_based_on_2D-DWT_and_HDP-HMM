function g = golden_path(name)
%GOLDEN_PATH Load a golden-vector file written by python/scripts/make_golden.py.
here = fileparts(mfilename('fullpath'));
g = load(fullfile(here, 'golden', [name '.mat']));
end
