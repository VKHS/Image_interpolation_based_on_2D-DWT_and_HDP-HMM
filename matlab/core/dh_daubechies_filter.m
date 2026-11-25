function h = dh_daubechies_filter(N)
%DH_DAUBECHIES_FILTER Extremal-phase Daubechies scaling filter (2N taps, sum = sqrt(2)).
%   Spectral factorisation of the closed-form product filter; used only by the
%   non-symmetrised Daub-8 baseline of the ablation study.
if nargin < 1, N = 8; end
coeffs = zeros(1, N);
for k = 0:N-1
    coeffs(k + 1) = nchoosek(N - 1 + k, k);
end
yr = roots(fliplr(coeffs));
p = 1;
for k = 1:N
    p = conv(p, [1 1]);
end
for i = 1:numel(yr)
    b = 2 - 4 * yr(i);
    disc = sqrt(complex(b * b - 4));
    z1 = (b + disc) / 2;
    z2 = (b - disc) / 2;
    if abs(z1) < 1
        z = z1;
    else
        z = z2;
    end
    p = conv(p, [1, -z]);
end
h = real(p);
h = h * sqrt(2) / sum(h);
end
