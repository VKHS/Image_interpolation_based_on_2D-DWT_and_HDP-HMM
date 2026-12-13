function setup_paths()
%SETUP_PATHS Add the MATLAB implementation to the path (run once per session).
%   >> run('matlab/setup_paths.m')   or   >> cd matlab; setup_paths
%   Requires base MATLAB only (R2016b or newer: implicit expansion, repelem);
%   no Image Processing, Wavelet or Statistics toolbox is used.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'core'), fullfile(here, 'inference'), fullfile(here, 'metrics'), ...
        fullfile(here, 'baselines'), fullfile(here, 'demos'), fullfile(here, 'tests'));
fprintf('DWT-HDP-HMM interpolation: MATLAB paths added (%s)\n', here);
end
