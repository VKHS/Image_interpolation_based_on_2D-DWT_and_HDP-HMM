function test_metrics_golden()
%TEST_METRICS_GOLDEN PSNR, SSIM, FSIM, phase congruency and EPSNR match Python.
g = golden_path('golden_metrics');
dh_assert_close(dh_psnr(g.im1, g.im2), g.psnr, 1e-12, 'PSNR');
dh_assert_close(dh_ssim(g.im1, g.im2), g.ssim, 1e-12, 'SSIM');
dh_assert_close(dh_phase_congruency(g.im1), g.pc, 1e-9, 'phase congruency');
dh_assert_close(dh_fsim(g.im1, g.im2), g.fsim, 1e-10, 'FSIM');
dh_assert_close(dh_fsim(g.big1, g.big2), g.fsim_big, 1e-10, 'FSIM (down-sampled path)');
dh_assert_close(double(dh_edge_metrics('mask', g.im1)), g.mask, 0, 'Sobel edge mask');
dh_assert_close(dh_edge_metrics('epsnr', g.im1, g.im2), g.epsnr, 1e-12, 'EPSNR');
assert(abs(dh_ssim(g.im1, g.im1) - 1) < 1e-12 && abs(dh_fsim(g.im1, g.im1) - 1) < 1e-12);
end
