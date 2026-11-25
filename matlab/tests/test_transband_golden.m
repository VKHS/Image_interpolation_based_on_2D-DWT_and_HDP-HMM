function test_transband_golden()
%TEST_TRANSBAND_GOLDEN Trans-band computation matches Python.
g = golden_path('golden_transband');
dh_assert_close(dh_spline_matrix(8), g.S8, 1e-12, 'spline matrix (centered)');
dh_assert_close(dh_spline_matrix(8, 'grid'), g.S8g, 1e-12, 'spline matrix (grid)');
dh_assert_close(dh_transband(g.B, 'LH'), g.T_LH, 1e-11, 'LH');
dh_assert_close(dh_transband(g.B, 'HL'), g.T_HL, 1e-11, 'HL');
dh_assert_close(dh_transband(g.B, 'HH'), g.T_HH, 1e-11, 'HH');
dh_assert_close(dh_transband(g.B, 'LH', 'paper', 'grid'), g.T_LHg, 1e-11, 'LH grid');
dh_assert_close(dh_transband(g.B, 'LH', 'spline'), g.T_LHs, 1e-11, 'LH spline-only');
dh_assert_close(dh_cpcf_expand(g.v, 1), g.cp, 1e-12, 'CPCF centered');
dh_assert_close(dh_cpcf_expand(g.v, 1, 'grid'), g.cpg, 1e-12, 'CPCF grid');
end
