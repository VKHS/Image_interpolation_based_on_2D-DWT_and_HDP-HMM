function test_stochastic_golden()
%TEST_STOCHASTIC_GOLDEN Forest sampler, EM on a forest and the exact partition chain against Python.
g = golden_path('golden_stochastic');
par = g.parent(:);
y = g.y(:);
pr = g.prior;
leaf = struct('stt', g.stt(:), 'stw', g.stw(:), 'sww', g.sww(:), 'C', 4);
for c = {'blocked', 'sticky'}
    q = c{1};
    f = @(k) g.([q '_' k]);
    st = struct('z', g.z0(:), 'hyper', f('hyper'), 'beta', f('beta'), 'pi0', f('pi0'), 'Pi', f('Pi'), 'mu', f('mu'), ...
                'sig2', f('sig2'), 'ra', f('ra'), 'rs2', f('rs2'));
    if strcmp(q, 'blocked'), lf = leaf; else, lf = []; end
    [st, tr] = dh_forest_gibbs(par, y, st, pr, 20, DhRng(2022), 'sticky', strcmp(q, 'sticky'), 'leaf', lf);
    dh_assert_close(tr.z, f('Z'), 0, [q ' sampler: states of 20 sweeps']);
    dh_assert_close(tr.loglik, f('ll'), 1e-9, [q ' sampler: log-likelihood']);
    dh_assert_close(st.mu, f('mu_end'), 1e-9, [q ' sampler: means after 20 sweeps']);
    dh_assert_close(st.Pi, f('Pi_end'), 1e-9, [q ' sampler: transition matrix after 20 sweeps']);
    dh_assert_close(st.hyper, f('hyper_end'), 1e-8, [q ' sampler: concentrations']);
end
st = struct('pi0', g.em_pi00, 'Pi', g.em_Pi0, 'mu', g.em_mu0, 'sig2', g.em_sig20, 'ra', zeros(1, 3), 'rs2', ones(1, 3));
[st, trace, G] = dh_forest_em(par, y, st, pr, 12, -Inf);
dh_assert_close(trace, g.em_trace, 1e-10, 'EM: log-likelihood of 12 iterations');
dh_assert_close(st.mu, g.em_mu, 1e-10, 'EM: means');
dh_assert_close(st.sig2, g.em_sig2, 1e-10, 'EM: variances');
dh_assert_close(st.Pi, g.em_Pi, 1e-9, 'EM: transition matrix');
dh_assert_close(sum(G, 2), ones(numel(y), 1), 1e-12, 'EM: marginals');
s0 = dh_forest_start(par, y, g.z0(:), 5, pr);
dh_assert_close(s0.mu, g.blocked_mu, 1e-12, 'start: means');
dh_assert_close(s0.Pi, g.blocked_Pi, 1e-12, 'start: transition matrix');
% the exact chain
ex = dh_exact_posterior(dh_inf_problem(g.pc_Y, g.pc_W, g.pc_cfg));
dh_assert_close(ex.log_weights, g.pc_log_pi, 1e-8, 'log posterior of the partitions');
ch = dh_partition_chain(g.pc_log_pi);
n = numel(ch.pi);
dh_assert_close(ch.K(g.pc_seed, :), g.pc_row, 1e-12, 'transition probabilities from the two-state seed');
dh_assert_close(ch.pi * ch.K, ch.pi, 1e-13, 'stationarity');
dh_assert_close(ch.lambda2, g.pc_lambda2, 1e-7, 'second eigenvalue');
dh_assert_close(ch.hit((1:n) == g.pc_top), g.pc_hit, 1e-9, 'hitting times');
dh_assert_close(ch.tv(g.pc_seed, 8), g.pc_tv, 1e-11, 'total-variation distance');
dh_assert_close(ch.variance(max(ch.partitions, [], 2) + 1), g.pc_variance, 1e-10, 'CLT variance');
end
