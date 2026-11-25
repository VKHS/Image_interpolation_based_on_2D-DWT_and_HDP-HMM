function model = dh_load_model(path)
%DH_LOAD_MODEL Load a model saved by python Model.save('*.mat') or dh_save_model.
d = load(path);
cfg = dh_config();
cfg.degradation = strtrim(char(d.degradation));
cfg.interscale.gain_model = strtrim(char(d.gain_model));
cfg.interscale.transband_mode = strtrim(char(d.transband_mode));
cfg.interscale.alignment = strtrim(char(d.alignment));
names = {'LH', 'HL', 'HH'};
ism = struct('cfg', cfg.interscale, 'seconds', 0);
for o = 1:3
    n = names{o};
    S = double(d.([n '_nsamples']));
    samples = cell(1, S);
    if S > 0
        pi0 = d.([n '_pi0']); Pi = d.([n '_Pi']); mu = d.([n '_mu']);
        sig2 = d.([n '_sig2']); ra = d.([n '_ra']);
        K = size(pi0, 2);
        if ndims(Pi) == 2, Pi = reshape(Pi, 1, K, K); end
        for i = 1:S
            samples{i} = struct('pi0', pi0(i, :), 'Pi', reshape(Pi(i, :, :), K, K), 'mu', mu(i, :), ...
                                'sig2', sig2(i, :), 'ra', ra(i, :));
        end
    end
    ism.(n) = struct('mean', d.([n '_mean'])(:)', 'std', d.([n '_std'])(:)', ...
                     'constant_gain', double(d.([n '_const_gain'])), 'samples', {samples});
end
c = d.c(:)';
h = dh_filters('full', c);
model = struct('c', c, 'h', h, 'g', dh_filters('qmf', h), 'interscale', ism, 'cfg', cfg, ...
               'filter_result', [], 'train_seconds', 0);
end
