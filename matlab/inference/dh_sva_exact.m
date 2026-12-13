function [lab, F, costs] = dh_sva_exact(P, lam, lam1, lam2)
%DH_SVA_EXACT Global minimum of the asymp-iHMM objective over all partitions of the bins.
%   With no penalties given, lambda = 2 s^2 and lambda_1 = lambda_2 = s^2 log(J T), s^2 the pooled
%   within-bin variance (python sva_default_lambdas).
if nargin < 2
    if P.J < 2
        s2 = P.prior.b0 / max(P.prior.a0 - 1, 1e-3);
    else
        s2 = sum(P.swyy - P.swy .^ 2 ./ P.sw) / (P.J * P.T - P.T);
    end
    N = max(P.J * P.T, 2);
    lam = 2 * s2;
    lam1 = s2 * log(N);
    lam2 = s2 * log(N);
end
parts = dh_set_partitions(P.T);
costs = zeros(size(parts, 1), 1);
for b = 1:size(parts, 1)
    costs(b) = dh_sva_cost(P, parts(b, :), lam, lam1, lam2);
end
[F, i] = min(costs);
lab = parts(i, :);
end
