function ism = dh_train_interscale(pairs, h, cfg, rng, verbose)
%DH_TRAIN_INTERSCALE Inter-scale HDP-HMM over coarse-to-fine chains (one model per orientation).
%   Chain nodes: level 3, level 2, level 1 (Gaussian emissions on standardised
%   log-magnitudes) and level 0 (regression emission w_c ~ N(a_k t_c, s2_k) on the
%   2x2 children, t_c = trans-band estimate, w_c = true level-0 coefficient of the
%   HR residual).  Mirror of python train_interscale.
if nargin < 5, verbose = false; end
t0 = tic;
names = {'LH', 'HL', 'HH'};
J = numel(pairs);
obsL = cell(3, J); WL = cell(3, J); TL = cell(3, J);
for j = 1:J
    X = pairs{j}{1};
    Y = pairs{j}{2};
    dec = dh_wavedec2(X, h, 3, cfg.mode);
    W0 = cell(1, 3);
    [W0{1}, W0{2}, W0{3}] = dh_residual_details(X, Y, h, cfg.mode);
    for o = 1:3
        T = dh_transband(dec.details{1}{o}, names{o}, cfg.transband_mode, cfg.alignment);
        obs = dh_chain_observations(dec, o);
        Wc = dh_children(W0{o});
        Tc = dh_children(T);
        N = size(obs, 1);
        stride = max(1, ceil(N / cfg.max_chains_per_pair));
        sel = (mod(j - 1, stride):stride:N-1) + 1;
        obsL{o, j} = obs(sel, :);
        WL{o, j} = Wc(sel, :);
        TL{o, j} = Tc(sel, :);
    end
end
ism = struct('cfg', cfg, 'seconds', 0);
for o = 1:3
    obs = vertcat(obsL{o, :});
    Wc = vertcat(WL{o, :});
    Tc = vertcat(TL{o, :});
    mu_ = mean(obs, 1);
    sd_ = std(obs, 1, 1) + 1e-12;
    Ys = (obs - mu_) ./ sd_;
    Y4 = [Ys, nan(size(Ys, 1), 1)];
    om = struct('mean', mu_, 'std', sd_, 'constant_gain', sum(Tc(:) .* Wc(:)) / max(sum(Tc(:) .^ 2), 1e-12), ...
                'samples', {{}}, 'n_states_trace', [], 'loglik_trace', [], 'final_z', [], ...
                'n_chains', size(Ys, 1));
    if strcmp(cfg.gain_model, 'hdp')
        model = DhHdpHmm(cfg.hdp, rng);
        z3 = dh_two_state_assignment(Ys, 0);
        z = [z3, z3(:, 3)];
        model.init_params_from_assignment(Y4, z, Wc, Tc);
        samples = {};
        for it = 0:cfg.sweeps-1
            z = model.sweep(Y4, Wc, Tc);
            if it >= cfg.burn_in && mod(it - cfg.burn_in, cfg.thin) == 0
                samples{end + 1} = model.snapshot(); %#ok<AGROW>
            end
        end
        om.samples = samples;
        om.n_states_trace = model.log.n_states;
        om.loglik_trace = model.log.loglik;
        om.final_z = z;
        if verbose
            fprintf('  %s: %d chains, occupied states %d, kept samples %d\n', names{o}, ...
                    size(Ys, 1), model.log.n_states(end), numel(samples));
        end
    end
    ism.(names{o}) = om;
end
ism.seconds = toc(t0);
end
