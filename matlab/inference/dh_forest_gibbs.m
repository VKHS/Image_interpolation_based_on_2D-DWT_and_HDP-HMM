function [st, tr] = dh_forest_gibbs(parent, y, st, prior, sweeps, rng, varargin)
%DH_FOREST_GIBBS Blocked Gibbs sampler of the weak-limit HDP-HMM on a forest (docs/16).
%   [st, tr] = dh_forest_gibbs(parent, y, st, prior, sweeps, rng, 'sticky', false, 'leaf', [])
%
%   Sequences and wavelet quad-trees are forests: parent(i) < i, 0 for a root.
%   y      (n x 1) observations, NaN = missing
%   st     state: z (n x 1, labels 1..K), hyper = [S rho gamma], beta, pi0 (1 x K), Pi (K x K),
%          mu, sig2, ra, rs2 (1 x K); see dh_forest_start
%   prior  m0 k0 a0 b0 (emissions), r0 l0 c0 d0 (regressions at the leaves), a_S b_S a_g b_g a_rho b_rho
%   rng    DhRng;  leaf: struct stt, stw, sww, C (dh_forest_loglik)
%   tr     z (n x sweeps), loglik, mu (sweeps x K), n_states
%   Mirror of blocked_sweep in python stochastic/reference.py: with the same seed the sampled states
%   are the same in Python, in the C kernel and in MATLAB.
o = struct('sticky', false, 'leaf', []);
for i = 1:2:numel(varargin), o.(varargin{i}) = varargin{i + 1}; end
n = numel(y);
K = numel(st.mu);
tr.z = zeros(n, sweeps);
tr.loglik = zeros(sweeps, 1);
tr.mu = zeros(sweeps, K);
tr.n_states = zeros(sweeps, 1);
for s = 1:sweeps
    [st, tr.loglik(s)] = one_sweep(parent, y(:), st, prior, rng, o);
    tr.z(:, s) = st.z;
    tr.mu(s, :) = st.mu;
    tr.n_states(s) = numel(unique(st.z));
end
end

function [st, ll] = one_sweep(parent, y, st, pr, rng, o)
n = numel(y);
K = numel(st.mu);
% 1. states: upward pass, then one draw per node from the roots down
[B, ~, ll] = dh_forest_upward(parent, dh_forest_loglik(y, st, o.leaf), st.pi0, st.Pi);
z = st.z(:);
for i = 1:n
    if parent(i) > 0, row = st.Pi(z(parent(i)), :); else, row = st.pi0; end
    z(i) = dh_categorical(row .* B(i, :), rng.uniform1());
end
st.z = z;
% 2. transition counts (first row: roots) and Chinese-restaurant tables
from = ones(n, 1);
from(parent > 0) = 1 + z(parent(parent > 0));
N = accumarray([from, z], 1, [K + 1, K]);
S = st.hyper(1);
rho = st.hyper(2) * o.sticky;
conc = [S * st.beta; S * ((1 - rho) * repmat(st.beta, K, 1) + rho * eye(K))];
m = zeros(K + 1, K);
for r = 1:K + 1
    for k = 1:K
        if N(r, k) > 0
            c = max(conc(r, k), 1e-300);
            m(r, k) = sum(rng.uniform(N(r, k)) < c ./ (c + (0:N(r, k) - 1)'));
        end
    end
end
mk = sum(m, 1);
W = 0;
if o.sticky                                    % tables that the self-transition bias explains
    for j = 1:K
        q = rho / (rho + (1 - rho) * st.beta(j));
        w = 0;
        if m(j + 1, j) > 0, w = sum(rng.uniform(m(j + 1, j)) < q); end
        mk(j) = mk(j) - w;
        W = W + w;
    end
end
% 3. concentrations, with beta and Pi integrated out
slw = 0;
ss = 0;
for nr = sum(N, 2)'
    if nr > 0
        slw = slw + log(max(rng.beta(S + 1, nr), 1e-300));
        ss = ss + (rng.uniform1() < nr / (nr + S));
    end
end
st.hyper(1) = rng.gamma(pr.a_S + sum(m(:)) - ss) / (pr.b_S - slw);
if o.sticky
    st.hyper(2) = rng.beta(pr.a_rho + W, pr.b_rho + sum(sum(m(2:end, :))) - W);
end
f = @(x) pr.a_g * x - pr.b_g * exp(x) + gammaln(exp(x)) - gammaln(exp(x) + sum(mk)) ...
         + sum(gammaln(exp(x) / K + mk) - gammaln(exp(x) / K));
st.hyper(3) = exp(slice_sample(f, log(st.hyper(3)), rng));
% 4. global weights and transition rows
S = st.hyper(1);
rho = st.hyper(2) * o.sticky;
st.beta = rng.dirichlet(st.hyper(3) / K + mk);
st.pi0 = rng.dirichlet(S * st.beta + N(1, :));
for j = 1:K
    st.Pi(j, :) = rng.dirichlet(S * ((1 - rho) * st.beta + rho * ((1:K) == j)) + N(j + 1, :));
end
% 5. emissions
ok = ~isnan(y);
[st.mu, st.sig2] = draw_nig(z(ok), ones(sum(ok), 1), y(ok), y(ok) .^ 2, 1, [pr.m0 pr.k0 pr.a0 pr.b0], K, rng);
if ~isempty(o.leaf)
    on = ~isnan(o.leaf.sww(:));
    [st.ra, st.rs2] = draw_nig(z(on), o.leaf.stt(on), o.leaf.stw(on), o.leaf.sww(on), o.leaf.C, ...
                               [pr.r0 pr.l0 pr.c0 pr.d0], K, rng);
end
end

function [mn, vr] = draw_nig(z, xx, xy, yy, per_node, p, K, rng)
% conjugate draws for y ~ N(mean_k x, var_k)
mn = zeros(1, K);
vr = zeros(1, K);
for k = 1:K
    s = z == k;
    kn = p(2) + sum(xx(s));
    m = (p(2) * p(1) + sum(xy(s))) / kn;
    a = p(3) + 0.5 * per_node * sum(s);
    b = p(4) + 0.5 * max(p(2) * p(1) ^ 2 + sum(yy(s)) - kn * m ^ 2, 0);
    vr(k) = b / rng.gamma(a);
    mn(k) = m + sqrt(vr(k) / kn) * rng.normal1();
end
end

function x1 = slice_sample(f, x0, rng)
% univariate slice sampler with stepping out and shrinkage (Neal 2003), width 1, at most 32 steps
y = f(x0) + log(rng.uniform1());
left = x0 - rng.uniform1();
right = left + 1;
j = floor(32 * rng.uniform1());
k = 31 - j;
while j > 0 && f(left) > y, left = left - 1; j = j - 1; end
while k > 0 && f(right) > y, right = right + 1; k = k - 1; end
while true
    x1 = left + rng.uniform1() * (right - left);
    if f(x1) > y, return; end
    if x1 < x0, left = x1; else, right = x1; end
end
end
