function varargout = dh_dp(op, varargin)
%DH_DP Dirichlet-process side examples (mirror of python dwt_hdphmm/examples/dp.py).
%
%   w          = dh_dp('stick_breaking', alpha, n_atoms, rng)   GEM(alpha) weights, truncated
%   Ew         = dh_dp('expected_stick_weights', alpha, n_atoms) (1/(1+alpha)) (alpha/(1+alpha))^(k-1)
%   [z, K]     = dh_dp('crp', n, alpha, rng)        table of each customer (1-based) and number of
%                                                    occupied tables after each customer
%   EK         = dh_dp('expected_tables', n, alpha) E[K_i] = sum_{l<=i} alpha / (alpha + l - 1)
%   m          = dh_dp('crt_sample', n, a, rng)     tables ~ CRT(n, a) = sum_i Bernoulli(a / (a + i))
%   p          = dh_dp('crt_pmf', n, a)             exact P(m | n, a), m = 0..n (p(1) is m = 0)
%   beta       = dh_dp('weak_limit_weights', gamma, K, rng)      Dir(gamma/K, ..., gamma/K)
%   [beta, Pi] = dh_dp('hdp_hmm_prior', alpha, gamma, K, rng)   beta ~ Dir(gamma/K), Pi(j,:) ~ Dir(alpha beta)
%
%   rng is a DhRng; every draw consumes it in the order of the Python functions, so both
%   languages produce the same numbers.
switch op
    case 'stick_breaking'
        alpha = varargin{1}; n = varargin{2}; rng = varargin{3};
        v = zeros(1, n);
        for k = 1:n
            v(k) = rng.beta(1, alpha);
        end
        rest = [1, cumprod(1 - v(1:end - 1))];
        varargout{1} = v .* rest;
    case 'expected_stick_weights'
        alpha = varargin{1}; n = varargin{2};
        varargout{1} = (1 / (1 + alpha)) * (alpha / (1 + alpha)) .^ (0:n - 1);
    case 'crp'
        n = varargin{1}; alpha = varargin{2}; rng = varargin{3};
        u = rng.uniform(n);
        counts = zeros(1, 0);
        z = zeros(1, n);
        K = zeros(1, n);
        for i = 1:n
            k = dh_categorical([counts, alpha], u(i));
            if k == numel(counts) + 1
                counts(end + 1) = 1; %#ok<AGROW>
            else
                counts(k) = counts(k) + 1;
            end
            z(i) = k;
            K(i) = numel(counts);
        end
        varargout{1} = z;
        varargout{2} = K;
    case 'expected_tables'
        n = varargin{1}; alpha = varargin{2};
        varargout{1} = cumsum(alpha ./ (alpha + (1:n) - 1));
    case 'crt_sample'
        n = varargin{1}; a = varargin{2}; rng = varargin{3};
        u = rng.uniform(n);
        i = (0:n - 1)';
        varargout{1} = sum(u < a ./ (a + i));
    case 'crt_pmf'
        n = varargin{1}; a = varargin{2};
        ls = -inf(1, n + 1);                       % log |s(i, m)|, entry m + 1
        ls(1) = 0;
        for i = 0:n - 1                            % |s(i+1, m)| = i |s(i, m)| + |s(i, m-1)|
            if i > 0, li = log(i); else, li = -inf; end
            nw = -inf(1, n + 1);
            nw(2:end) = logaddexp(ls(2:end) + li, ls(1:end - 1));
            nw(1) = ls(1) + li;
            ls = nw;
        end
        m = 0:n;
        lp = ls + m * log(a) + gammaln(a) - gammaln(a + n);
        p = exp(lp - max(lp));
        varargout{1} = p / sum(p);
    case 'weak_limit_weights'
        gamma = varargin{1}; K = varargin{2}; rng = varargin{3};
        varargout{1} = rng.dirichlet(gamma / K * ones(1, K));
    case 'hdp_hmm_prior'
        alpha = varargin{1}; gamma = varargin{2}; K = varargin{3}; rng = varargin{4};
        beta = rng.dirichlet(gamma / K * ones(1, K));
        Pi = zeros(K, K);
        for j = 1:K
            Pi(j, :) = rng.dirichlet(alpha * beta);
        end
        varargout{1} = beta;
        varargout{2} = Pi;
    otherwise
        error('dh_dp:op', 'unknown operation %s', op);
end
end

function z = logaddexp(x, y)
mx = max(x, y);
z = mx + log(exp(x - mx) + exp(y - mx));
z(isinf(mx) & mx < 0) = -inf;
end
