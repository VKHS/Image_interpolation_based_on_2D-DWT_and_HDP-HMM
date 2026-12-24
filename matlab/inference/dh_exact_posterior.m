function post = dh_exact_posterior(P, varargin)
%DH_EXACT_POSTERIOR Exact posterior of the filter learner by enumerating all partitions of the bins.
%   post = dh_exact_posterior(P, 'model', 'weak-limit'|'hdp', 'hyper', 'integrate'|'fixed', ...
%                             'alpha', 1, 'gamma', 1, 'grid', 81, 'lo', 1e-4, 'hi', 50)
%   Mirror of python inference.exact.ExactEnumeration (docs/14, Sect. 14.2): transition rows, global
%   weights and emissions are integrated out in closed form; alpha and gamma are integrated on a
%   logarithmic grid (trapezoid rule in log alpha, log gamma) or held fixed.
%   Fields: partitions (B x T, 0-based labels), weights, log_weights (B x 1), log_evidence, amp_mean, amp_sd,
%   coassign, n_states, alpha (mean, s.d.), gamma (mean, s.d.), and the alpha-gamma posterior.
o = struct('model', 'weak-limit', 'hyper', 'integrate', 'alpha', 1, 'gamma', 1, 'grid', 81, ...
           'lo', 1e-4, 'hi', 50);
for i = 1:2:numel(varargin)
    o.(varargin{i}) = varargin{i + 1};
end
pr = P.prior;
T = P.T;
parts = dh_set_partitions(T);
B = size(parts, 1);
if strcmp(o.model, 'hdp'), K = Inf; else, K = pr.K; end
lev = zeros(B, 1);
for b = 1:B
    lev(b) = partition_log_evidence(P, parts(b, :));
end
if strcmp(o.hyper, 'integrate')
    [a, la] = log_grid(o.lo, o.hi, o.grid);
    [g, lg] = log_grid(o.lo, o.hi, o.grid);
    la = la + log_gamma_pdf(a, pr.a_alpha, pr.b_alpha);
    lg = lg + log_gamma_pdf(g, pr.a_gamma, pr.b_gamma);
    [A, G] = ndgrid(a, g);
    base = la(:) + lg(:)';
    joint = zeros(B, numel(a), numel(g));
    for b = 1:B
        joint(b, :, :) = dh_log_prior_partition(dh_franchise_terms(parts(b, :)), A, G, K) + base + lev(b);
    end
    logZ = lse(joint(:));
    lw = lse_dims(joint, [2 3]) - logZ;
    w = exp(lw);
    pag = exp(reshape(lse_dims(joint, 1), numel(a), numel(g)) - logZ);
    pa = sum(pag, 2);
    pgm = sum(pag, 1)';
    post.alpha = [a(:)' * pa, sqrt(max(pa' * (a(:) .^ 2) - (a(:)' * pa) ^ 2, 0))];
    post.gamma = [g(:)' * pgm, sqrt(max(pgm' * (g(:) .^ 2) - (g(:)' * pgm) ^ 2, 0))];
    post.alpha_grid = a(:);
    post.gamma_grid = g(:);
    post.post_alpha_gamma = pag;
else
    lp = zeros(B, 1);
    for b = 1:B
        lp(b) = dh_log_prior_partition(dh_franchise_terms(parts(b, :)), o.alpha, o.gamma, K);
    end
    joint = lp + lev;
    logZ = lse(joint);
    lw = joint - logZ;
    w = exp(lw);
    post.alpha = [o.alpha, 0];
    post.gamma = [o.gamma, 0];
end
post.partitions = parts;
post.weights = w(:);
post.log_weights = lw(:);
post.log_evidence = logZ;
post.log_evidence_partition = lev;
[post.amp_mean, post.amp_sd, post.coassign, post.n_states] = summarize(P, parts, post.weights);
end

% ------------------------------------------------------------------------------------ helpers
function e = partition_log_evidence(P, lab)
pr = P.prior;
e = 0;
for c = 0:max(lab)
    s = lab == c;
    e = e + dh_nig_log_evidence_w(sum(P.n(s)), sum(P.sw(s)), sum(P.swy(s)), sum(P.swyy(s)), sum(P.slw(s)), ...
                                  pr.m0, pr.k0, pr.a0, pr.b0);
end
end

function [m1, sd, C, ns] = summarize(P, parts, w)
pr = P.prior;
T = P.T;
m1 = zeros(1, T);
m2 = zeros(1, T);
C = zeros(T);
ns = zeros(1, T);
for b = 1:size(parts, 1)
    if w(b) == 0, continue; end
    lab = parts(b, :);
    mean_t = zeros(1, T);
    var_t = zeros(1, T);
    for c = 0:max(lab)
        s = lab == c;
        kn = pr.k0 + sum(P.sw(s));
        mn = (pr.k0 * pr.m0 + sum(P.swy(s))) / kn;
        an = pr.a0 + 0.5 * sum(P.n(s));
        bn = pr.b0 + 0.5 * max(pr.k0 * pr.m0 ^ 2 + sum(P.swyy(s)) - kn * mn * mn, 0);
        mean_t(s) = mn;
        var_t(s) = bn / ((an - 1) * kn);
    end
    m1 = m1 + w(b) * mean_t;
    m2 = m2 + w(b) * (var_t + mean_t .^ 2);
    C = C + w(b) * double(lab(:) == lab(:)');
    ns(max(lab) + 1) = ns(max(lab) + 1) + w(b);
end
sd = sqrt(max(m2 - m1 .^ 2, 0));
end

function [x, lw] = log_grid(lo, hi, n)
u = linspace(log(lo), log(hi), n);
du = u(2) - u(1);
w = repmat(du, 1, n);
w([1 end]) = 0.5 * du;
x = exp(u);
lw = log(w) + u;
end

function v = log_gamma_pdf(x, shape, rate)
v = shape * log(rate) - gammaln(shape) + (shape - 1) * log(x) - rate * x;
end

function v = lse(x)
x = x(:);
m = max(x);
v = m + log(sum(exp(x - m)));
end

function v = lse_dims(X, dims)
m = X;
for d = dims
    m = max(m, [], d);
end
s = exp(X - m);
for d = dims
    s = sum(s, d);
end
v = m + log(s);
v = squeeze(v);
end
