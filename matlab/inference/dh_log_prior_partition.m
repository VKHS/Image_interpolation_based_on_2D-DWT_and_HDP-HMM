function lp = dh_log_prior_partition(tm, alpha, gamma, K)
%DH_LOG_PRIOR_PARTITION log p(partition | alpha, gamma) of the HDP-HMM (python log_prior_partition).
%   alpha, gamma: arrays of equal size; K = truncation of the weak limit, K = Inf for the exact HDP.
sz = size(alpha);
a = alpha(:);
g = gamma(:);
rest = zeros(numel(a), 1);
for r = 1:numel(tm.n_rest)
    rest = rest + gammaln(a) - gammaln(a + tm.n_rest(r));
end
C = numel(tm.combos_m);
inner = zeros(numel(a), C);
for c = 1:C
    mt = tm.combos_m(c);
    col = tm.combos_col(c, :);
    if isinf(K)
        top = tm.k * log(g) + gammaln(g) - gammaln(g + mt) + sum(gammaln(col));
    else
        gk = g / K;
        top = gammaln(g) - gammaln(g + mt);
        for j = 1:numel(col)
            top = top + gammaln(gk + col(j)) - gammaln(gk);
        end
    end
    inner(:, c) = tm.combos_logs(c) + mt * log(a) + top;
end
mx = max(inner, [], 2);
lab = 0;
if ~isinf(K)
    lab = gammaln(K + 1) - gammaln(K - tm.k + 1);
end
lp = reshape(rest + lab + mx + log(sum(exp(inner - mx), 2)), sz);
end
