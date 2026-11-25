function test_filters_golden()
%TEST_FILTERS_GOLDEN Daub-8 start, symmetric filter bank and QMF match Python.
g = golden_path('golden_filters');
c = dh_filters('daub8');
dh_assert_close(c, g.c_start, 1e-12, 'Daub-8 start half filter');
dh_assert_close(dh_filters('amp', c), g.A_start, 1e-12, 'amplitude samples');
dh_assert_close(dh_filters('full', c), g.h_sym, 1e-12, 'symmetric filter');
dh_assert_close(dh_filters('qmf', dh_filters('full', c)), g.g_sym, 1e-12, 'QMF highpass');
dh_assert_close(dh_daubechies_filter(8), g.db8, 1e-9, 'time-domain Daub-8');
dh_assert_close(dh_daub_magnitude(linspace(0, pi, 33), 8), g.mag, 1e-12, 'closed-form magnitude');
dh_assert_close(dh_filters('grid', c), g.grid, 1e-12, 'paper grid');
dh_assert_close(dh_filters('dct', 8), g.D, 1e-12, 'DCT design matrix');
end
