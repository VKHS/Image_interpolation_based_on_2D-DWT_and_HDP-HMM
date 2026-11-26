function out = dh_mcmc_diagnostics(op, varargin)
%DH_MCMC_DIAGNOSTICS MCMC diagnostics (mirror of python dwt_hdphmm/diagnostics.py).
%
%   rho = dh_mcmc_diagnostics('autocorr', x, max_lag)  normalised autocorrelation, lags 0..max_lag
%   tau = dh_mcmc_diagnostics('iat', x, c)             integrated autocorrelation time,
%                                                       tau = 1 + 2 sum_{k=1}^{W} rho_k with Sokal's
%                                                       window W = min{W : W >= c tau(W)} (c = 5)
%   n   = dh_mcmc_diagnostics('ess', chains, c)         effective sample size, sum over chains of n / tau
%   r   = dh_mcmc_diagnostics('rhat', chains, rank)     split R-hat, rank-normalised unless rank = false
%   z   = dh_mcmc_diagnostics('rank_normalize', chains) pooled ranks -> normal quantiles
%   P   = dh_mcmc_diagnostics('coassignment', paths)    P(i, j) = fraction of draws with z_i == z_j
%
%   chains: m x n (one chain per row, burn-in removed); paths: S x T sampled state paths.
%   Base MATLAB only (the normal quantile is -sqrt(2) * erfcinv(2 p)).
switch op
    case 'autocorr'
        x = double(varargin{1}(:));
        n = numel(x);
        max_lag = n - 1;
        if numel(varargin) >= 2 && ~isempty(varargin{2}), max_lag = varargin{2}; end
        xc = x - mean(x);
        v = (xc' * xc) / n;
        if v == 0
            out = [1; zeros(max_lag, 1)];
            return;
        end
        nfft = 2 ^ nextpow2(2 * n - 1);
        f = fft(xc, nfft);
        acov = real(ifft(f .* conj(f)));
        out = acov(1:max_lag + 1) / n / v;
    case 'iat'
        x = double(varargin{1}(:));
        c = 5;
        if numel(varargin) >= 2 && ~isempty(varargin{2}), c = varargin{2}; end
        if numel(x) < 4 || var(x, 1) == 0
            out = 1;
            return;
        end
        rho = dh_mcmc_diagnostics('autocorr', x);
        taus = 2 * cumsum(rho) - 1;                 % tau(W) = 1 + 2 sum_{k=1}^{W} rho_k
        W = (0:numel(taus) - 1)';
        w = find(W >= c * taus, 1);
        if isempty(w), w = numel(taus); end
        out = max(taus(w), 1 / numel(x));
    case 'ess'
        chains = double(varargin{1});
        if isvector(chains), chains = chains(:)'; end
        c = 5;
        if numel(varargin) >= 2 && ~isempty(varargin{2}), c = varargin{2}; end
        out = 0;
        for i = 1:size(chains, 1)
            out = out + size(chains, 2) / dh_mcmc_diagnostics('iat', chains(i, :), c);
        end
    case 'rank_normalize'
        chains = double(varargin{1});
        S = numel(chains);
        r = average_ranks(chains(:));
        p = (r - 0.375) / (S + 0.25);
        out = reshape(-sqrt(2) * erfcinv(2 * p), size(chains));
    case 'rhat'
        chains = double(varargin{1});
        if isvector(chains), chains = chains(:)'; end
        use_rank = true;
        if numel(varargin) >= 2 && ~isempty(varargin{2}), use_rank = varargin{2}; end
        n = size(chains, 2);
        h = floor(n / 2);
        if h < 2
            out = NaN;
            return;
        end
        halves = [chains(:, 1:h); chains(:, n - h + 1:n)];
        if use_rank
            halves = dh_mcmc_diagnostics('rank_normalize', halves);
        end
        means = mean(halves, 2);
        Wv = mean(var(halves, 0, 2));
        B = h * var(means, 0);
        if Wv == 0
            if B == 0, out = 1; else, out = Inf; end
            return;
        end
        var_plus = (h - 1) / h * Wv + B / h;
        out = sqrt(var_plus / Wv);
    case 'coassignment'
        paths = varargin{1};
        T = size(paths, 2);
        out = zeros(T, T);
        for i = 1:T
            for j = 1:T
                out(i, j) = mean(paths(:, i) == paths(:, j));
            end
        end
    otherwise
        error('dh_mcmc_diagnostics:op', 'unknown operation %s', op);
end
end

function r = average_ranks(v)
% ranks 1..N with ties replaced by their average (scipy rankdata, method 'average')
N = numel(v);
[vs, order] = sort(v);
r = zeros(N, 1);
i = 1;
while i <= N
    j = i;
    while j < N && vs(j + 1) == vs(i)
        j = j + 1;
    end
    r(order(i:j)) = (i + j) / 2;
    i = j + 1;
end
end
