function st = dh_forest_start(parent, y, z, K, prior)
%DH_FOREST_START State of the forest sampler from an assignment z (labels 1..K): parameters at their
%   posterior means, transition rows from the counts plus one.  Input of dh_forest_gibbs and dh_forest_em;
%   mirror of initial_state in python stochastic/samplers.py (Gaussian emissions).
y = y(:);
z = z(:);
ok = ~isnan(y);
cnt = accumarray(z(ok), 1, [K, 1])';
sy = accumarray(z(ok), y(ok), [K, 1])';
syy = accumarray(z(ok), y(ok) .^ 2, [K, 1])';
kn = prior.k0 + cnt;
mu = (prior.k0 * prior.m0 + sy) ./ kn;
b = prior.b0 + 0.5 * max(prior.k0 * prior.m0 ^ 2 + syy - kn .* mu .^ 2, 0);
ch = parent > 0;
N = accumarray([z(parent(ch)), z(ch)], 1, [K, K]);
n0 = accumarray(z(~ch), 1, [K, 1])';
beta = accumarray(z, 1, [K, 1])' + 1 / K;
st = struct('z', z, 'hyper', [1 0 1], 'beta', beta / sum(beta), 'pi0', (n0 + 1) / sum(n0 + 1), ...
            'Pi', (N + 1) ./ sum(N + 1, 2), 'mu', mu, 'sig2', b ./ (prior.a0 + 0.5 * cnt - 1), ...
            'ra', prior.r0 * ones(1, K), 'rs2', prior.d0 / (prior.c0 - 1) * ones(1, K));
end
