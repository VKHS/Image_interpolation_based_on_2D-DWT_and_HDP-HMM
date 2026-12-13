function f = dh_em_fit(P, K, rng, max_iter, tol)
%DH_EM_FIT One Baum-Welch EM run on the shared chain (mirror of python inference.optim.em_fit).
%   Maximum likelihood for pi0 and A, posterior mode for the NIG emissions; means start at the
%   weighted means of K bins chosen by the portable generator (same draws as Python).
if nargin < 4, max_iter = 500; end
if nargin < 5, tol = 1e-10; end
pr = P.prior;
T = P.T;
ybar = P.swy ./ P.sw;
[~, order] = sort(rng.uniform(T));
mu = ybar(order(1:K));
s2 = repmat(max(pooled_var(P), 1e-8), 1, K);
pi0 = repmat(1 / K, 1, K);
A = repmat(1 / K, K, K);
trace = [];
for it = 1:max_iter
    lL = node_loglik(P, mu, s2);
    [r, xi, logZ] = dh_forward_backward(log(pi0 + 1e-300), log(A + 1e-300), lL);
    trace(end + 1) = logZ + sum(log_nig(mu, s2, pr)); %#ok<AGROW>
    pi0 = r(1, :) / sum(r(1, :));
    A = normalise_rows(sum(xi, 3));
    [mu, s2] = nig_mode(P, r);
    if numel(trace) > 1 && abs(trace(end) - trace(end - 1)) <= tol * max(1, abs(trace(end)))
        break;
    end
end
lL = node_loglik(P, mu, s2);
[~, ~, logZ] = dh_forward_backward(log(pi0 + 1e-300), log(A + 1e-300), lL);
trace(end + 1) = logZ + sum(log_nig(mu, s2, pr));
f = struct('K', K, 'mu', mu, 's2', s2, 'pi0', pi0, 'A', A, 'loglik', logZ, 'objective', trace(end), ...
           'trace', trace);
end

function L = node_loglik(P, mu, s2)
quad = (P.swyy(:) - 2 * mu .* P.swy(:) + mu .^ 2 .* P.sw(:)) ./ s2;
L = -0.5 * P.n(:) .* (log(2 * pi) + log(s2)) + 0.5 * P.slw(:) - 0.5 * quad;
end

function v = log_nig(mu, s2, p)
v = p.a0 * log(p.b0) - gammaln(p.a0) + 0.5 * log(p.k0 / (2 * pi)) - (p.a0 + 1.5) * log(s2) ...
    - (2 * p.b0 + p.k0 * (mu - p.m0) .^ 2) ./ (2 * s2);
end

function [mu, s2] = nig_mode(P, R)
p = P.prior;
S = R' * [P.n(:), P.sw(:), P.swy(:), P.swyy(:)];
kn = p.k0 + S(:, 2);
mn = (p.k0 * p.m0 + S(:, 3)) ./ kn;
an = p.a0 + 0.5 * S(:, 1);
bn = p.b0 + 0.5 * max(p.k0 * p.m0 ^ 2 + S(:, 4) - kn .* mn .* mn, 0);
mu = mn';
s2 = (bn ./ (an + 1.5))';
end

function C = normalise_rows(C)
s = sum(C, 2);
U = repmat(1 / size(C, 2), size(C));
nz = s > 0;
C(nz, :) = C(nz, :) ./ s(nz);
C(~nz, :) = U(~nz, :);
end

function v = pooled_var(P)
if P.J < 2
    v = P.prior.b0 / max(P.prior.a0 - 1, 1e-3);
else
    v = sum(P.swyy - P.swy .^ 2 ./ P.sw) / (P.J * P.T - P.T);
end
end
