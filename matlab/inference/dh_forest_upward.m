function [B, U, ll] = dh_forest_upward(parent, L, pi0, Pi)
%DH_FOREST_UPWARD Upward pass of a hidden Markov model on a forest (docs/16, Sect. 16.2).
%   parent (n x 1): parent(i) < i, 0 for a root;  L (n x K): log p(data of node i | state k).
%   B(i, k) ~ p(data at and below node i | z_i = k), normalised;  U(i, k) = sum_l Pi(k, l) B(i, l);
%   ll = log p(data).  Mirror of upward in python stochastic/reference.py.
[n, K] = size(L);
mx = max(L, [], 2);
B = exp(L - mx);
U = ones(n, K);
ll = sum(mx);
for i = n:-1:1
    s = sum(B(i, :));
    B(i, :) = B(i, :) / s;
    ll = ll + log(s);
    p = parent(i);
    if p > 0
        U(i, :) = (Pi * B(i, :)')';
        B(p, :) = B(p, :) .* U(i, :);
    else
        ll = ll + log(pi0(:)' * B(i, :)');
    end
end
end
