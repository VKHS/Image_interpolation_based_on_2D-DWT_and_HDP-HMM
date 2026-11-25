function test_filter_learning_golden()
%TEST_FILTER_LEARNING_GOLDEN Highest-PSNR fit and sequential HDP-HMM filter learning match Python.
g = golden_path('golden_filter_learning');
pairs = {{g.X1, g.Y1}, {g.X2, g.Y2}, {g.X3, g.Y3}};
[c, sse] = dh_lm_fit(g.X1, g.Y1, dh_filters('daub8'), 6);
dh_assert_close(c, g.c_lm, 1e-7, 'LM half filter');
dh_assert_close(sse, g.sse, 1e-6, 'LM sum of squared errors');
cfg = dh_filter_learning_config('sweeps_per_pair', 5, 'final_sweeps', 20, 'lm_iters', 4);
res = dh_learn_filter(pairs, cfg, DhRng(2022));
dh_assert_close(res.pair_estimates, g.est, 1e-7, 'per-pair estimates');
dh_assert_close(res.n_states_trace, g.n_states, 0, 'occupied-state trace');
dh_assert_close(res.alpha_trace, g.alpha_trace, 1e-7, 'alpha trace');
dh_assert_close(res.gamma_trace, g.gamma_trace, 1e-7, 'gamma trace');
dh_assert_close(res.state_path, g.path, 0, 'final state path');
dh_assert_close(res.posterior_amplitude, g.post_amp, 1e-7, 'posterior amplitudes');
dh_assert_close(res.c, g.c, 1e-7, 'learned half filter');
end
