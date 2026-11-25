function res = dh_learn_filter(pairs, cfg, rng, verbose)
%DH_LEARN_FILTER Sequential HDP-HMM learning of the 2D-DWT filter bank.
%   res = dh_learn_filter(pairs, cfg, rng)
%   pairs : cell array of {X_lr, Y_hr} LR-HR pairs ("binary sets")
%   cfg   : dh_filter_learning_config()
%   rng   : DhRng
%   Per pair: highest-PSNR filter (dh_lm_fit) -> normalised frequency-domain
%   coefficients a_j (bins 1..M-1; DC = 1) -> CRP seating of the first pair
%   (Eq. (7)-(10)) against the two-state Daub-8 seed -> blocked Gibbs cycle
%   (collapsed node blocks + HDP-HMM updates, each pair weighted by the
%   precision of its Laplace likelihood) -> posterior mean amplitude ->
%   symmetric filter, which starts the next pair.  Mirror of python learn_filter.
if nargin < 4, verbose = false; end
t0 = tic;
M = cfg.half_length;
c_start = dh_filters('daub8', M);
a_start = dh_filters('amp', c_start) / sqrt(2);
J = numel(pairs);
est = zeros(J, M);
amps = zeros(J, M);
post_amp = zeros(J, M);
res = struct();
res.c_start = c_start;

if ~cfg.use_hdp
    c = c_start;
    for j = 1:J
        cj = dh_lm_fit(pairs{j}{1}, pairs{j}{2}, c, cfg.lm_iters, cfg.mode);
        est(j, :) = cj;
        amps(j, :) = dh_filters('amp', cj) / sqrt(2);
    end
    c = dh_pooled_lm(pairs, mean(est, 1), cfg);
    post_amp = repmat(dh_filters('amp', c) / sqrt(2), J, 1);
    res.c = c; res.pair_estimates = est; res.pair_amplitudes = amps;
    res.posterior_amplitude = post_amp; res.posterior_sd = zeros(1, M);
    res.state_path = zeros(1, M - 1); res.n_states_trace = []; res.loglik_trace = [];
    res.alpha_trace = []; res.gamma_trace = []; res.final_state = []; res.seconds = toc(t0);
    return;
end

model = DhHdpHmm(cfg.hdp, rng);
Y_seed = a_start(2:end);                                % free bins (DC fixed at 1)
z_seed = dh_two_state_assignment(Y_seed, cfg.two_state_threshold);
model.init_params_from_assignment(Y_seed, z_seed);
Yseq = zeros(0, M - 1);
path = z_seed;
c_cur = c_start;
sd = zeros(1, M);
vlap = zeros(J, M - 1);
for j = 1:J
    [cj, ~, cv] = dh_lm_fit(pairs{j}{1}, pairs{j}{2}, c_cur, cfg.lm_iters, cfg.mode);
    aj = dh_filters('amp', cj) / sqrt(2);
    est(j, :) = cj;
    amps(j, :) = aj;
    vlap(j, :) = max(diag(cv)' / 2, 1e-300);         % Laplace variances of a_j (bins 1..M-1)
    if cfg.precision_weights
        vv = vlap(1:j, :);
        Wt = median(vv(:)) ./ vv;                     % relative precisions, typical weight 1
    else
        Wt = ones(j, M - 1);
    end
    if j == 1
        path = model.crp_seat(aj(2:end), Y_seed, z_seed);
    end
    Yseq = [Yseq; aj(2:end)]; %#ok<AGROW>
    if j == J
        n_sw = cfg.final_sweeps;
    else
        n_sw = cfg.sweeps_per_pair;
    end
    burn = floor(cfg.burn_in_frac * n_sw);
    acc = zeros(1, M - 1);
    acc2 = zeros(1, M - 1);
    cnt = 0;
    for it = 0:n_sw-1
        path = model.sweep_shared_collapsed(Yseq, path, Wt);
        if it >= burn
            a_s = model.st.mu(path);
            acc = acc + a_s;
            acc2 = acc2 + a_s .* a_s;
            cnt = cnt + 1;
        end
    end
    a_post = [1, acc / cnt];
    sd = [0, sqrt(max(acc2 / cnt - (acc / cnt) .^ 2, 0))];
    post_amp(j, :) = a_post;
    c_cur = dh_filters('half', a_post * sqrt(2));
    if verbose
        fprintf('  pair %3d/%d: occupied states %2d, alpha %.2f, gamma %.2f\n', j, J, ...
                model.log.n_states(end), model.st.alpha, model.st.gamma);
    end
end
res.c = c_cur;
res.pair_estimates = est;
res.pair_amplitudes = amps;
res.posterior_amplitude = post_amp;
res.posterior_sd = sd;
res.state_path = path;
res.n_states_trace = model.log.n_states;
res.loglik_trace = model.log.loglik;
res.alpha_trace = model.log.alpha;
res.gamma_trace = model.log.gamma;
res.final_state = model.snapshot();
res.seconds = toc(t0);
end
