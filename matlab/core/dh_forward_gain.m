function G = dh_forward_gain(s, Ys)
%DH_FORWARD_GAIN Predictive gain sum_k P(z_0 = k | y_3, y_2, y_1) a_k for one posterior sample.
[N, T] = size(Ys);
K = numel(s.mu);
mu = reshape(s.mu, 1, 1, K);
sig2 = reshape(s.sig2, 1, 1, K);
L = -0.5 * (log(2 * pi) + log(sig2)) - (Ys - mu) .^ 2 ./ (2 * sig2);
lik = exp(L - max(L, [], 3));
a = s.pi0(:)' .* reshape(lik(:, 1, :), N, K) + 1e-300;
a = a ./ sum(a, 2);
for t = 2:T
    a = (a * s.Pi) .* reshape(lik(:, t, :), N, K) + 1e-300;
    a = a ./ sum(a, 2);
end
p0 = a * s.Pi;
G = p0 * s.ra(:);
end
