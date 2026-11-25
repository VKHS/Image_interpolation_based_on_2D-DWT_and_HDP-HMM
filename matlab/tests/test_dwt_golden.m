function test_dwt_golden()
%TEST_DWT_GOLDEN Matrix 2D-DWT matches Python (symmetric, Haar and periodic Daub-8).
g = golden_path('golden_dwt');
hs = dh_filters('full', dh_filters('daub8'));
[LL, LH, HL, HH] = dh_dwt2(g.X, hs);
dh_assert_close(LL, g.LL, 1e-11, 'LL'); dh_assert_close(LH, g.LH, 1e-11, 'LH');
dh_assert_close(HL, g.HL, 1e-11, 'HL'); dh_assert_close(HH, g.HH, 1e-11, 'HH');
dh_assert_close(dh_idwt2(LL, LH, HL, HH, hs), g.rec, 1e-11, 'inverse');
[LL, LH, HL, HH] = dh_dwt2(g.X, dh_filters('haar'));
dh_assert_close(LL, g.LLh, 1e-11, 'Haar LL'); dh_assert_close(LH, g.LHh, 1e-11, 'Haar LH');
dh_assert_close(HL, g.HLh, 1e-11, 'Haar HL'); dh_assert_close(HH, g.HHh, 1e-11, 'Haar HH');
[LL, LH, HL, HH] = dh_dwt2(g.X, dh_daubechies_filter(8), 'periodic');
dh_assert_close(LL, g.LLp, 1e-9, 'periodic LL'); dh_assert_close(LH, g.LHp, 1e-9, 'periodic LH');
dh_assert_close(HL, g.HLp, 1e-9, 'periodic HL'); dh_assert_close(HH, g.HHp, 1e-9, 'periodic HH');
dh_assert_close(dh_analysis_matrix(hs, 32), g.A32, 1e-12, 'analysis matrix (symmetric)');
dh_assert_close(dh_analysis_matrix(dh_daubechies_filter(8), 32, 'periodic'), g.P32, 1e-9, 'analysis matrix (periodic)');
dec = dh_wavedec2(g.X64, hs, 3);
dh_assert_close(dec.LL, g.LL3, 1e-10, 'LL3');
dh_assert_close(dec.details{1}{1}, g.LH1, 1e-10, 'LH1');
dh_assert_close(dec.details{2}{2}, g.HL2, 1e-10, 'HL2');
dh_assert_close(dec.details{3}{3}, g.HH3, 1e-10, 'HH3');
dh_assert_close(dh_wzp(g.Xs, hs), g.wzp_out, 1e-11, 'wavelet zero padding');
end
