function L = dh_forest_loglik(y, st, leaf)
%DH_FOREST_LOGLIK log p(data of node i | state k) on a forest -> (n x K).
%   y (n x 1), NaN = missing;  leaf = [] or struct with stt, stw, sww (NaN = no regression) and C:
%   sums of the C pairs (t, w) of a node, w ~ N(ra_k t, rs2_k).
n = numel(y);
K = numel(st.mu);
y = y(:);
ok = ~isnan(y);
y(~ok) = 0;
s2 = st.sig2(:)';
L = zeros(n, K);
L(ok, :) = -0.5 * (log(2 * pi) + log(s2)) - (y(ok) - st.mu(:)') .^ 2 ./ (2 * s2);
if ~isempty(leaf)
    on = ~isnan(leaf.sww(:));
    ra = st.ra(:)';
    r2 = st.rs2(:)';
    q = leaf.sww(on) - 2 * ra .* leaf.stw(on) + ra .^ 2 .* leaf.stt(on);
    L(on, :) = L(on, :) - 0.5 * leaf.C * (log(2 * pi) + log(r2)) - q ./ (2 * r2);
end
end
