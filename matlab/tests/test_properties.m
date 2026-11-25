function test_properties()
%TEST_PROPERTIES Mathematical properties that do not depend on golden data.
X = mod((1:32)' * (1:48), 251);

% perfect reconstruction: Haar (symmetric) and orthonormal Daub-8 (periodic)
for c = {{dh_filters('haar'), 'symmetric'}, {dh_daubechies_filter(8), 'periodic'}}
    h = c{1}{1}; mode = c{1}{2};
    [LL, LH, HL, HH] = dh_dwt2(X, h, mode);
    dh_assert_close(dh_idwt2(LL, LH, HL, HH, h, mode), X, 1e-10, ['PR ' mode]);
end

% symmetrised Daub-8 is near-PR and reproduces |H_db8| on the 16-point grid
hs = dh_filters('full', dh_filters('daub8'));
[LL, LH, HL, HH] = dh_dwt2(X, hs);
assert(dh_psnr(X, dh_idwt2(LL, LH, HL, HH, hs)) > 60, 'near perfect reconstruction');
dh_assert_close(dh_filters('amp', dh_filters('daub8')), dh_daub_magnitude(pi * (0:7) / 8), 1e-12, 'grid');

% orientation naming: LH responds to horizontal edges
E = zeros(32); E(17:end, :) = 100;
[~, LH, HL] = dh_dwt2(E, hs);
assert(sum(LH(:) .^ 2) > 1e3 * max(sum(HL(:) .^ 2), 1e-12), 'LH = horizontal edges');

% wavelet zero padding keeps constants
dh_assert_close(dh_wzp(77 * ones(16, 24), hs), 77 * ones(32, 48), 1e-9, 'WZP constant');

% curvature-preserving curve fitting: no overshoot at a step, exact on quadratics
s = dh_cpcf_expand([0 0 0 0 10 10 10 10]', 1);
assert(min(s) >= -1e-12 && max(s) <= 10 + 1e-12, 'CPCF overshoot');
x = (0:9)';
u = (0:19)' / 2 - 0.25;
q = dh_cpcf_expand(0.5 * (x - 4.3) .^ 2, 1);
dh_assert_close(q(4:end-3), 0.5 * (u(4:end-3) - 4.3) .^ 2, 1e-12, 'CPCF quadratic');

% QMF highpass of a symmetric lowpass is antisymmetric with zero DC
g = dh_filters('qmf', hs);
dh_assert_close(g, -fliplr(g), 1e-15, 'antisymmetric highpass');
assert(abs(sum(g)) < 1e-12, 'zero DC');
end
