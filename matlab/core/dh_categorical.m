function idx = dh_categorical(P, u)
%DH_CATEGORICAL Inverse-CDF sampling of one category per row of P (1-based indices).
%   Rows of P need not be normalised.  The comparison cdf < u * total is
%   evaluated left to right, as in python rng.categorical.
cdf = cumsum(P, 2);
thr = u(:) .* cdf(:, end);
idx = sum(cdf < thr, 2) + 1;
idx = min(idx, size(P, 2));
end
