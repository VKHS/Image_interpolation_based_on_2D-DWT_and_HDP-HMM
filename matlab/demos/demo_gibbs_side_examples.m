%DEMO_GIBBS_SIDE_EXAMPLES Gibbs-sampling side examples of docs/10_gibbs_sampling.md.
%   1. bivariate normal: single-site Gibbs is an AR(1) chain with coefficient rho^2; ESS per
%      1,000 sweeps against (1 - rho^2) / (1 + rho^2) and against joint (blocked) draws;
%   2. two-component mixture: label switching and why R-hat needs label-invariant summaries;
%   3. HMM with four persistent states: FFBS (blocked, the update of the method) against
%      single-site state updates, both inside the HDP-HMM sweep of DhHdpHmm.
%   The seeds are those of python/scripts/figures_gibbs.py and run_gibbs_runs.py; both
%   languages share the portable generator, so the printed numbers can be compared with docs/10.
%   >> cd matlab; setup_paths; demo_gibbs_side_examples

%% 1. bivariate normal (Sect. 10.3)
rhos = [0 0.3 0.5 0.7 0.8 0.9 0.95 0.98 0.99];
fprintf('\n1. Bivariate normal, 20,000 sweeps per rho\n   rho   ESS/1000 (Gibbs)   theory   ESS/1000 (blocked)\n');
for i = 1:numel(rhos)
    rho = rhos(i);
    d = gibbs_bivariate(rho, 20000, DhRng(10 + i - 1));
    b = blocked_bivariate(rho, 20000, DhRng(30 + i - 1));
    fprintf('   %.2f  %10.1f  %14.1f  %12.1f\n', rho, ...
            dh_mcmc_diagnostics('ess', d(2:end, 1)) / 20, 1000 * (1 - rho ^ 2) / (1 + rho ^ 2), ...
            dh_mcmc_diagnostics('ess', b(:, 1)) / 20);
end
for rho = [0.5 0.9 0.99]
    d = gibbs_bivariate(rho, 40000, DhRng(3));
    ac = dh_mcmc_diagnostics('autocorr', d(1001:end, 1), 5);
    fprintf('   rho = %.2f: lag-1 autocorrelation %.4f (rho^2 = %.4f)\n', rho, ac(2), rho ^ 2);
end

%% 2. mixture: label switching (Sect. 10.4)
[y, ~] = simulate_mixture(400, [0.4 0.6], [-2 2], [0.8 0.8], DhRng(5));
muA = gmm_gibbs(y, 2, 800, DhRng(6), 10, [-2 2]);
muB = gmm_gibbs(y, 2, 800, DhRng(7), 10, [2 -2]);
r_raw = dh_mcmc_diagnostics('rhat', [muA(201:end, 1)'; muB(201:end, 1)']);
r_min = dh_mcmc_diagnostics('rhat', [min(muA(201:end, :), [], 2)'; min(muB(201:end, :), [], 2)']);
fprintf('\n2. Separated components, two chains with opposite labellings\n');
fprintf('   R-hat of mu_1 (raw label) %.3f, of min(mu_1, mu_2) %.3f   (docs: 1.8 and 1.002)\n', r_raw, r_min);
[y2, ~] = simulate_mixture(200, [0.5 0.5], [-0.7 0.7], [0.6 0.6], DhRng(12));
mu2 = gmm_gibbs(y2, 2, 3000, DhRng(9), 2, []);
n_switch = sum(diff(sign(mu2(:, 1) - mu2(:, 2))) ~= 0);
fprintf('   overlapping components: %d label switches in 3,000 sweeps   (docs: 150)\n', n_switch);

%% 3. HMM: FFBS against single-site state updates (Sect. 10.5)
K_true = 4;
stay = 0.97;
P = (1 - stay) / (K_true - 1) * ones(K_true);
P(logical(eye(K_true))) = stay;
[Y, z_true] = simulate_hmm(10, 300, 0.25 * ones(1, K_true), P, [-4.5 -1.5 1.5 4.5], 0.9 * ones(1, K_true), DhRng(7));
cfg = dh_hdphmm_config('K', 12, 'm0', 0, 'k0', 0.01, 'a0', 2, 'b0', 1);
n_sweeps = 400;
fprintf('\n3. HMM, 10 sequences x 300 steps, 4 chains per update, %d sweeps, all started in one state\n', n_sweeps);
fprintf('   update        chain  purity error (last 50)  first sweep < 5 %%  states (last 50)\n');
schemes = {'FFBS', 'single-site'};
for s = 1:2
    for c = 0:3
        hmm = DhHdpHmm(cfg, DhRng(500 + c));
        z = ones(size(z_true));
        hmm.init_params_from_assignment(Y, z);
        pur = zeros(1, n_sweeps);
        for it = 1:n_sweeps
            if s == 1
                z = hmm.sweep(Y);
            else
                z = single_site_sweep(hmm, Y, z);
            end
            pur(it) = purity_error(z_true, z);
        end
        first = find(pur < 0.05, 1);
        if isempty(first), first_txt = 'never'; else, first_txt = sprintf('%d', first - 1); end
        fprintf('   %-12s  %d      %8.4f                %-8s           %.2f\n', schemes{s}, c, ...
                mean(pur(end - 49:end)), first_txt, mean(hmm.log.n_states(end - 49:end)));
    end
end

% =====================================================================================
function [draws, path] = gibbs_bivariate(rho, n, rng)
% systematic-scan Gibbs sampler of N(0, [1 rho; rho 1]) from (-2.5, 2.5)
s = sqrt(1 - rho ^ 2);
x = -2.5; y = 2.5;
z = rng.normal(2 * n);
draws = zeros(n + 1, 2);
path = zeros(2 * n + 1, 2);
draws(1, :) = [x, y];
path(1, :) = [x, y];
for i = 1:n
    x = rho * y + s * z(2 * i - 1);
    path(2 * i, :) = [x, y];
    y = rho * x + s * z(2 * i);
    path(2 * i + 1, :) = [x, y];
    draws(i + 1, :) = [x, y];
end
end

function b = blocked_bivariate(rho, n, rng)
% joint draws through the Cholesky factor (row-major pairs, as numpy's reshape(n, 2))
zz = reshape(rng.normal(2 * n), 2, n)';
L = [1 0; rho sqrt(1 - rho ^ 2)];
b = zz * L';
end

function [y, z] = simulate_mixture(n, w, means, sds, rng)
z = dh_categorical(repmat(w(:)', n, 1), rng.uniform(n));
means = means(:);
sds = sds(:);
y = means(z) + sds(z) .* rng.normal(n);
end

function mu_tr = gmm_gibbs(y, K, n_sweeps, rng, s0, init_means)
% data-augmentation Gibbs sampler of a K-component mixture (mirror of python gmm_gibbs)
y = y(:);
n = numel(y);
m0 = 0; a0 = 2; b0 = 1; a_dir = 1;
if isempty(init_means)
    mu = sort(y(floor(linspace(0, n - 1, K)) + 1))';
else
    mu = init_means(:)';
end
sig2 = var(y, 1) * ones(1, K);
w = ones(1, K) / K;
mu_tr = zeros(n_sweeps, K);
for it = 1:n_sweeps
    lp = log(w) - 0.5 * (log(2 * pi) + log(sig2)) - (y - mu) .^ 2 ./ (2 * sig2);
    p = exp(lp - max(lp, [], 2));
    z = dh_categorical(p, rng.uniform(n));
    cnt = accumarray(z, 1, [K, 1])';
    w = rng.dirichlet(a_dir + cnt);
    for k = 1:K
        yk = y(z == k);
        v = 1 / (1 / s0 ^ 2 + cnt(k) / sig2(k));
        m = v * (m0 / s0 ^ 2 + sum(yk) / sig2(k));
        mu(k) = m + sqrt(v) * rng.normal1();
        sig2(k) = (b0 + 0.5 * sum((yk - mu(k)) .^ 2)) / rng.gamma(a0 + 0.5 * cnt(k));
    end
    mu_tr(it, :) = mu;
end
end

function [y, z] = simulate_hmm(N, T, pi0, P, means, sds, rng)
z = zeros(N, T);
z(:, 1) = dh_categorical(repmat(pi0, N, 1), rng.uniform(N));
for t = 2:T
    z(:, t) = dh_categorical(P(z(:, t - 1), :), rng.uniform(N));
end
e = reshape(rng.normal(N * T), T, N)';          % row-major, as numpy's reshape(N, T)
y = means(z) + sds(z) .* e;
end

function z = single_site_sweep(hmm, Y, z)
% the sweep of DhHdpHmm with z_t | z_{t-1}, z_{t+1}, y_t updates in place of FFBS
K = hmm.cfg.K;
s = hmm.st;
logL = hmm.emission_loglik(Y);
[N, T] = size(z);
lpi0 = log(s.pi0 + 1e-300);
lPi = log(s.Pi + 1e-300);
for t = 1:T
    lp = reshape(logL(:, t, :), N, K);
    if t == 1
        lp = lp + lpi0;
    else
        lp = lp + lPi(z(:, t - 1), :);
    end
    if t < T
        lp = lp + lPi(:, z(:, t + 1))';
    end
    z(:, t) = dh_categorical(exp(lp - max(lp, [], 2)), hmm.rng.uniform(N));
end
[n0, n] = DhHdpHmm.counts(z, K);
m = hmm.sample_tables(n0, n);
hmm.st.beta = hmm.rng.dirichlet(hmm.st.gamma / K + sum(m, 1));
hmm.st.pi0 = hmm.rng.dirichlet(hmm.st.alpha * hmm.st.beta + n0);
for j = 1:K
    hmm.st.Pi(j, :) = hmm.rng.dirichlet(hmm.st.alpha * hmm.st.beta + n(j, :));
end
hmm.sample_emissions(Y, z);
if hmm.cfg.resample_hyper
    hmm.sample_hyper(n0, n, m);
end
hmm.record(logL, z);
end

function e = purity_error(z_true, z)
% fraction of nodes outside the majority true state of their sampled state
a = z_true(:);
b = z(:);
err = 0;
for k = unique(b)'
    sel = b == k;
    err = err + nnz(sel) - max(accumarray(a(sel), 1));
end
e = err / numel(a);
end
