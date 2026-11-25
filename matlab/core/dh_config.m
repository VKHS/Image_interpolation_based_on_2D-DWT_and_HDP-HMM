function cfg = dh_config(preset)
%DH_CONFIG Model configuration (mirror of python model.Config).
%   cfg = dh_config()          default budget (1,000 posterior sweeps in the last cycle)
%   cfg = dh_config('paper')   the paper's budget: 10,000 posterior samples per cycle
%   cfg = dh_config('fast')    tiny budget for smoke tests
if nargin < 1, preset = 'default'; end
cfg = struct('seed', 2022, 'degradation', 'bicubic', ...
             'filter', dh_filter_learning_config(), ...
             'interscale', dh_interscale_config(), ...
             'learn_filter', true);
switch preset
    case 'default'
    case 'paper'
        cfg.filter.sweeps_per_pair = 10000;
        cfg.filter.final_sweeps = 10000;
    case 'fast'
        cfg.filter.sweeps_per_pair = 10;
        cfg.filter.final_sweeps = 40;
        cfg.filter.lm_iters = 4;
        cfg.interscale.sweeps = 20;
        cfg.interscale.burn_in = 10;
        cfg.interscale.thin = 5;
        cfg.interscale.max_chains_per_pair = 256;
    otherwise
        error('dh_config:preset', 'unknown preset %s', preset);
end
end
