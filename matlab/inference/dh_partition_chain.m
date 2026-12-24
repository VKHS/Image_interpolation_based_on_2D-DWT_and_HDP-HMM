function ch = dh_partition_chain(log_pi, T)
%DH_PARTITION_CHAIN The collapsed Gibbs sampler of the filter learner as a finite Markov chain (docs/16).
%   ch = dh_partition_chain(log_pi)     log_pi (877 x 1): log posterior of the partitions of the seven
%                                       bins in the order of dh_set_partitions(7), up to a constant
%                                       (field log_weights of dh_exact_posterior)
%   ch.K                transition matrix of one sweep: bin 1, then bin 2, ... redrawn given the others
%   ch.pi               stationary law
%   ch.lambda2          modulus of the second eigenvalue;  ch.relaxation_time = 1 / (1 - lambda2)
%   ch.hit(target)      expected sweeps until the chain first enters a set of partitions, from every state
%   ch.tv(start, S)     total-variation distance to pi after 0..S sweeps from partition number start
%   ch.variance(f)      variance constant of the central limit theorem for the average of f
%   Mirror of PartitionChain in python stochastic/chain.py.
if nargin < 2, T = 7; end
parts = dh_set_partitions(T);
nP = size(parts, 1);
lp = log_pi(:) - max(log_pi);
p = exp(lp) / sum(exp(lp));
K = eye(nP);
for t = 1:T
    rest = parts(:, [1:t - 1, t + 1:T]);
    for i = 1:nP, rest(i, :) = relabel(rest(i, :)); end
    [~, ~, nb] = unique(rest, 'rows');                 % partitions that agree on the other bins
    mx = accumarray(nb, lp, [], @max);
    w = exp(lp - mx(nb));
    s = accumarray(nb, w);
    q = w ./ s(nb);                                    % conditional law of bin t within its class
    A = sparse(1:nP, nb, 1, nP, max(nb));
    K = full((K * A) * A') .* q';
end
ch.K = K;
ch.pi = p';
e = sort(abs(eig(K - ones(nP, 1) * p')), 'descend');
ch.lambda2 = e(1);
ch.relaxation_time = 1 / (1 - e(1));
ch.hit = @(target) hitting(K, target(:));
ch.tv = @(start, S) distance(K, p', start, S);
ch.variance = @(f) clt_variance(K, p', f(:));
ch.partitions = parts;
end

function lab = relabel(x)
seen = -ones(1, max(x) + 1);
next = 0;
lab = x;
for i = 1:numel(x)
    if seen(x(i) + 1) < 0
        seen(x(i) + 1) = next;
        next = next + 1;
    end
    lab(i) = seen(x(i) + 1);
end
end

function h = hitting(K, target)
q = ~logical(target);
h = zeros(size(K, 1), 1);
h(q) = (eye(sum(q)) - K(q, q)) \ ones(sum(q), 1);
end

function d = distance(K, p, start, S)
mu = zeros(1, size(K, 1));
mu(start) = 1;
d = zeros(1, S + 1);
d(1) = 0.5 * sum(abs(mu - p));
for s = 1:S
    mu = mu * K;
    d(s + 1) = 0.5 * sum(abs(mu - p));
end
end

function v = clt_variance(K, p, f)
f = f - p * f;
n = numel(f);
g = (eye(n) - K + ones(n, 1) * p) \ f;                 % Poisson equation
v = 2 * (p * (f .* g)) - p * (f .* f);
end
