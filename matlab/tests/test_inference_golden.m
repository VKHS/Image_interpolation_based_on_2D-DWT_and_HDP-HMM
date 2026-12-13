function test_inference_golden()
%TEST_INFERENCE_GOLDEN Exact enumeration, EM and SVA of matlab/inference against Python.
g = golden_path('golden_inference');
P = dh_inf_problem(g.Y, g.W, g.cfg);
parts = dh_set_partitions(7);
dh_assert_close(parts, g.partitions, 0, 'Bell(7) partitions');
lp_wl = zeros(size(parts, 1), 1);
lp_hdp = zeros(size(parts, 1), 1);
for b = 1:size(parts, 1)
    tm = dh_franchise_terms(parts(b, :));
    lp_wl(b) = dh_log_prior_partition(tm, 0.7, 2.3, 12);
    lp_hdp(b) = dh_log_prior_partition(tm, 0.7, 2.3, Inf);
end
dh_assert_close(lp_wl, g.lp_wl, 1e-11, 'weak-limit partition prior');
dh_assert_close(lp_hdp, g.lp_hdp, 1e-11, 'HDP partition prior');
dh_assert_close(sum(exp(lp_wl)), 1, 1e-10, 'weak-limit prior normalisation');
ex = dh_exact_posterior(P, 'grid', 41);
dh_assert_close(ex.weights, g.ex_weights, 1e-10, 'exact posterior over partitions');
dh_assert_close(ex.log_evidence, g.ex_logZ, 1e-10, 'exact log evidence');
dh_assert_close(ex.amp_mean, g.ex_mean, 1e-10, 'posterior mean amplitudes');
dh_assert_close(ex.amp_sd, g.ex_sd, 1e-9, 'posterior s.d. of the amplitudes');
dh_assert_close(ex.coassign, g.ex_coassign, 1e-10, 'co-assignment');
dh_assert_close(ex.alpha, g.ex_alpha, 1e-9, 'alpha posterior');
dh_assert_close(ex.gamma, g.ex_gamma, 1e-9, 'gamma posterior');
exh = dh_exact_posterior(P, 'model', 'hdp', 'hyper', 'fixed', 'alpha', 1, 'gamma', 1);
dh_assert_close(exh.weights, g.exh_weights, 1e-10, 'exact HDP posterior, alpha = gamma = 1');
dh_assert_close(exh.log_evidence, g.exh_logZ, 1e-10, 'exact HDP log evidence');
em = dh_em_fit(P, 3, DhRng(5));
dh_assert_close(em.trace, g.em_trace, 1e-9, 'EM objective trace');
dh_assert_close(em.mu, g.em_mu, 1e-9, 'EM means');
dh_assert_close(em.A, g.em_A, 1e-8, 'EM transitions');
lam = g.sva_lambda;
costs = zeros(size(parts, 1), 1);
for b = 1:size(parts, 1)
    costs(b) = dh_sva_cost(P, parts(b, :), lam(1), lam(2), lam(3));
end
dh_assert_close(costs, g.sva_costs, 1e-10, 'SVA objective of every partition');
[lab, ~] = dh_sva_exact(P);
dh_assert_close(lab, g.sva_argmin, 0, 'SVA global minimum');
end
