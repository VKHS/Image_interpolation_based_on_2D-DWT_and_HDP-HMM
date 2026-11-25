function model = dh_train(pairs, cfg, verbose)
%DH_TRAIN Train the filter bank and the inter-scale model on LR-HR pairs.
%   model = dh_train(pairs, cfg)
%   pairs : cell array of {X_lr, Y_hr}
%   cfg   : dh_config()
%   model : struct with fields c (half filter), h, g, interscale, cfg,
%           filter_result, train_seconds
if nargin < 2 || isempty(cfg), cfg = dh_config(); end
if nargin < 3, verbose = false; end
rng = DhRng(cfg.seed);
t0 = tic;
if cfg.learn_filter
    if verbose, fprintf('[1/2] filter learning on %d LR-HR pairs\n', numel(pairs)); end
    fres = dh_learn_filter(pairs, cfg.filter, rng, verbose);
    c = fres.c;
else
    fres = [];
    c = dh_filters('daub8', cfg.filter.half_length);
end
if verbose, fprintf('[2/2] inter-scale HDP-HMM\n'); end
h = dh_filters('full', c);
ism = dh_train_interscale(pairs, h, cfg.interscale, rng, verbose);
model = struct('c', c, 'h', h, 'g', dh_filters('qmf', h), 'interscale', ism, 'cfg', cfg, ...
               'filter_result', fres, 'train_seconds', toc(t0));
end
