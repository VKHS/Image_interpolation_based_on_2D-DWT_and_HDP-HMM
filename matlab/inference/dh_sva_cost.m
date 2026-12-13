function [F, terms] = dh_sva_cost(P, labels, lam, lam1, lam2)
%DH_SVA_COST Asymp-iHMM objective of a labelled path (python inference.optim.sva_cost).
%   F = weighted SSE + lam * sum -log T + lam1 * sum_k (s_k - 1) + lam2 * (K - 1), with T the
%   empirical transition frequencies and s_k the number of distinct successors of state k.
lab = dh_canonical(labels);
K = max(lab) + 1;
sse = 0;
for c = 0:K - 1
    s = lab == c;
    sse = sse + sum(P.swyy(s)) - sum(P.swy(s)) ^ 2 / sum(P.sw(s));
end
n = zeros(K);
for t = 2:numel(lab)
    n(lab(t - 1) + 1, lab(t) + 1) = n(lab(t - 1) + 1, lab(t) + 1) + 1;
end
rows = sum(n, 2);
tr = 0;
succ = 0;
for k = 1:K
    if rows(k) > 0
        nz = n(k, :) > 0;
        tr = tr - sum(n(k, nz) .* log(n(k, nz) / rows(k)));
        succ = succ + nnz(nz) - 1;
    end
end
terms = [max(sse, 0), lam * tr, lam1 * succ, lam2 * (K - 1)];
F = sum(terms);
end
