function [st, trace, G] = dh_forest_em(parent, y, st, prior, max_iter, tol)
%DH_FOREST_EM EM (Baum-Welch) for a hidden Markov model with Gaussian emissions on a forest (docs/17).
%   [st, trace, G] = dh_forest_em(parent, y, st, prior, max_iter, tol)
%   The upward pass is that of dh_forest_gibbs; on the way down the states are averaged instead of drawn.
%   Maximum likelihood for pi0 and Pi, posterior mode for (mu, sig2) under the normal-inverse-gamma prior.
%   trace: log-likelihood before every iteration;  G (n x K): posterior marginals of the last iteration.
if nargin < 5, max_iter = 500; end
if nargin < 6, tol = 1e-9; end
y = y(:);
n = numel(y);
K = numel(st.mu);
ok = ~isnan(y);
trace = zeros(0, 1);
for it = 1:max_iter
    [B, U, ll] = dh_forest_upward(parent, dh_forest_loglik(y, st, []), st.pi0, st.Pi);
    trace(end + 1, 1) = ll; %#ok<AGROW>
    if it > 1 && trace(end) - trace(end - 1) < tol * (1 + abs(ll)), break; end
    G = zeros(n, K);
    X = zeros(K, K);
    for i = 1:n
        if parent(i) > 0
            pair = ((G(parent(i), :) ./ U(i, :))' .* st.Pi) .* B(i, :);
            X = X + pair;
            G(i, :) = sum(pair, 1);
        else
            G(i, :) = st.pi0 .* B(i, :) / (st.pi0 * B(i, :)');
        end
    end
    cnt = sum(G(ok, :), 1);
    kn = prior.k0 + cnt;
    st.mu = (prior.k0 * prior.m0 + y(ok)' * G(ok, :)) ./ kn;
    b = prior.b0 + 0.5 * (prior.k0 * prior.m0 ^ 2 + (y(ok) .^ 2)' * G(ok, :) - kn .* st.mu .^ 2);
    st.sig2 = b ./ (prior.a0 + 0.5 * cnt + 1.5);
    p0 = sum(G(parent == 0, :), 1);
    st.pi0 = p0 / sum(p0);
    st.Pi = X ./ sum(X, 2);
end
end
