function [r, xi, logZ] = dh_forward_backward(lp0, lA, lL)
%DH_FORWARD_BACKWARD Smoothed marginals of one chain from log potentials (python inference.hmm).
%   lp0 (1 x K), lA (K x K), lL (T x K) -> r (T x K), xi (K x K x T-1), log normaliser.
[T, K] = size(lL);
la = zeros(T, K);
la(1, :) = lp0(:)' + lL(1, :);
for t = 2:T
    la(t, :) = lse_cols(la(t - 1, :)' + lA) + lL(t, :);
end
lb = zeros(T, K);
for t = T - 1:-1:1
    lb(t, :) = lse_rows(lA + (lL(t + 1, :) + lb(t + 1, :)))';
end
logZ = lse_vec(la(T, :));
r = exp(la + lb - logZ);
xi = zeros(K, K, max(T - 1, 0));
for t = 1:T - 1
    xi(:, :, t) = exp(la(t, :)' + lA + (lL(t + 1, :) + lb(t + 1, :)) - logZ);
end
end

function v = lse_cols(M)
m = max(M, [], 1);
v = m + log(sum(exp(M - m), 1));
end

function v = lse_rows(M)
m = max(M, [], 2);
v = m + log(sum(exp(M - m), 2));
end

function v = lse_vec(x)
m = max(x);
v = m + log(sum(exp(x - m)));
end
