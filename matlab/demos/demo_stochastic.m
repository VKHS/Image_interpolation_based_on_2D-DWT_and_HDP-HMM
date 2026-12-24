%DEMO_STOCHASTIC Gibbs sampling and EM as stochastic processes (docs/16_gibbs_as_a_stochastic_process.md, docs/17).
%   >> cd matlab; setup_paths; demo_stochastic
%   1. The collapsed Gibbs sampler of the filter learner written down as an 877 x 877 transition matrix:
%      relaxation time, expected sweeps to the most probable partition, distance to the posterior.
%   2. One hidden Markov sequence, one upward pass, two ways down: the blocked Gibbs sampler draws the
%      states, EM averages them.  Segmentation error after every pass over the data.
fprintf('1. The sampler as a Markov chain on 877 partitions (3 pairs, bins 1-4 near 1, bins 5-7 near 0.45)\n');
g = golden_path('golden_stochastic');
ex = dh_exact_posterior(dh_inf_problem(g.pc_Y, g.pc_W, g.pc_cfg));
ch = dh_partition_chain(ex.log_weights);
[~, top] = max(ch.pi);
seed = find(all(ch.partitions == [0 0 0 0 1 1 1], 2));
h = ch.hit((1:numel(ch.pi)) == top);
fprintf('   most probable partition %s, probability %.3f\n', mat2str(ch.partitions(top, :) + 1), ch.pi(top));
fprintf('   second eigenvalue %.4f, relaxation time %.2f sweeps\n', ch.lambda2, ch.relaxation_time);
fprintf('   expected sweeps to it from the two-state seed %.2f, from the worst start %.2f\n', h(seed), max(h));
fprintf('   total-variation distance after 0..6 sweeps: %s\n', mat2str(round(1e4 * ch.tv(seed, 6)) / 1e4));

fprintf('\n2. Four states, 3 s.d. apart, self-transition 0.95: 2 sequences of 200\n');
rng = DhRng(7);
K0 = 4;
T = 200;
N = 2;
A = 0.05 / 3 * ones(K0) + (0.95 - 0.05 / 3) * eye(K0);
mu = [-4.5 -1.5 1.5 4.5];
par = zeros(N * T, 1);
z = zeros(N * T, 1);
for i = 1:N * T
    if mod(i, T) == 1
        z(i) = dh_categorical(ones(1, K0), rng.uniform1());
    else
        par(i) = i - 1;
        z(i) = dh_categorical(A(z(i - 1), :), rng.uniform1());
    end
end
y = mu(z)' + rng.normal(N * T);
prior = g.prior;
[~, o] = sort(y);                                   % start: four groups of equal size, in the order of y
z0 = zeros(N * T, 1);
z0(o) = ceil((1:N * T)' * K0 / (N * T));
sweeps = 40;
[~, tr] = dh_forest_gibbs(par, y, dh_forest_start(par, y, z0, 8, prior), prior, sweeps, rng);
err = zeros(sweeps, 1);
for s = 1:sweeps
    C = accumarray([z, tr.z(:, s)], 1);
    err(s) = 1 - sum(max(C, [], 1)) / numel(z);
end
[st, trace, G] = dh_forest_em(par, y, dh_forest_start(par, y, z0, K0, prior), prior, 200, 1e-9);
[~, ze] = max(G, [], 2);
C = accumarray([z, ze], 1);
fprintf('   Gibbs, 8 states allowed: error %.1f %% after 1 sweep, %.1f %% on average after 20; %d states in the last draw\n', ...
        100 * err(1), 100 * mean(err(21:end)), tr.n_states(end));
fprintf('   EM, 4 states: error %.1f %% after %d iterations; means %s\n', ...
        100 * (1 - sum(max(C, [], 1)) / numel(z)), numel(trace), mat2str(round(100 * sort(st.mu)) / 100));
