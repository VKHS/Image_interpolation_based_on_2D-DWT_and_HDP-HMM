function H = dh_daub_magnitude(omega, N)
%DH_DAUB_MAGNITUDE |H(w)| of the Daubechies scaling filter with N vanishing moments.
%   |H(w)|^2 = 2 cos^{2N}(w/2) sum_{k=0}^{N-1} C(N-1+k, k) sin^{2k}(w/2),
%   normalised so that |H(0)| = sqrt(2).  N = 8 is the paper's Daub-8.
if nargin < 2, N = 8; end
y = sin(omega / 2) .^ 2;
P = zeros(size(y));
for k = 0:N-1
    P = P + nchoosek(N - 1 + k, k) * y .^ k;
end
H = sqrt(max(2 * cos(omega / 2) .^ (2 * N) .* P, 0));
end
