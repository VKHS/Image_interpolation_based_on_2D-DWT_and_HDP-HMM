function test_rng_golden()
%TEST_RNG_GOLDEN Portable RNG streams match Python exactly.
g = golden_path('golden_rng');
r = DhRng(g.seed);
dh_assert_close(r.uniform(1000), g.u, 0, 'uniform stream');
dh_assert_close(r.normal(200), g.nrm, 1e-13, 'normals');
lg = zeros(1, numel(g.shapes));
for i = 1:numel(g.shapes)
    lg(i) = r.log_gamma(g.shapes(i));
end
dh_assert_close(lg, g.lg, 1e-12, 'log-gamma variates');
dh_assert_close(r.dirichlet([0.5, 1.0, 2.0, 1e-3]), g.dirv, 1e-12, 'dirichlet');
dh_assert_close(r.beta(2.0, 5.0), g.bet, 1e-12, 'beta');
assert(r.State == g.final_state, 'final LCG state differs');
assert(r.NDrawn == g.n_drawn, 'number of uniforms drawn differs');
% C++ std::minstd_rand reference value
r1 = DhRng(1);
r1.uniform(10000);
assert(r1.State == 399268537, 'MINSTD reference value');
end
