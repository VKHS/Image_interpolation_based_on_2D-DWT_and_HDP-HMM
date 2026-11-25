function dh_save_model(model, path)
%DH_SAVE_MODEL Save a model in the layout shared with python Model.save/.load (.mat).
d = struct();
d.c = model.c;
d.h = model.h;
d.g = model.g;
d.seed = model.cfg.seed;
d.degradation = model.cfg.degradation;
d.gain_model = model.interscale.cfg.gain_model;
d.transband_mode = model.interscale.cfg.transband_mode;
d.alignment = model.interscale.cfg.alignment;
names = {'LH', 'HL', 'HH'};
for o = 1:3
    om = model.interscale.(names{o});
    S = numel(om.samples);
    d.([names{o} '_mean']) = om.mean;
    d.([names{o} '_std']) = om.std;
    d.([names{o} '_const_gain']) = om.constant_gain;
    d.([names{o} '_nsamples']) = S;
    if S > 0
        K = numel(om.samples{1}.mu);
        pi0 = zeros(S, K); Pi = zeros(S, K, K); mu = zeros(S, K); sig2 = zeros(S, K); ra = zeros(S, K);
        for i = 1:S
            s = om.samples{i};
            pi0(i, :) = s.pi0; Pi(i, :, :) = reshape(s.Pi, 1, K, K);
            mu(i, :) = s.mu; sig2(i, :) = s.sig2; ra(i, :) = s.ra;
        end
        d.([names{o} '_pi0']) = pi0;
        d.([names{o} '_Pi']) = Pi;
        d.([names{o} '_mu']) = mu;
        d.([names{o} '_sig2']) = sig2;
        d.([names{o} '_ra']) = ra;
    else
        d.([names{o} '_pi0']) = zeros(0, 1);
    end
end
save(path, '-struct', 'd', '-v7');
end
