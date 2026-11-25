classdef DhHdpHmm < handle
%DHHDPHMM HDP-HMM with the blocked Gibbs sampler (weak-limit truncation).
%   Mirror of python dwt_hdphmm/hdphmm.py.  States are 1-based.
%
%   Model:  beta ~ Dir(gamma/K), pi_j ~ Dir(alpha*beta) (one group per current
%   state: G_Blue, G_Red, ... of Fig. 6), z_1 ~ pi_0, z_t | z_{t-1} ~ pi_{z_{t-1}},
%   y_t | z_t = k ~ N(mu_k, sig2_k) with (mu_k, sig2_k) ~ NIG(m0, k0, a0, b0),
%   optional leaf regression at the last node: w_c ~ N(a_k t_c, s2_k).
%
%   Random numbers per sweep (identical order to Python):
%     FFBS (nodes T..1, N uniforms each) -> CRT (one uniform per customer,
%     rows [initial, 1..K], states inner) -> beta -> pi_0 -> pi_j (j = 1..K)
%     -> Gaussian emissions (k: gamma, normal) -> leaf (k: gamma, normal)
%     -> alpha -> gamma.

    properties
        cfg     % configuration struct (dh_hdphmm_config)
        rng     % DhRng
        st      % state struct: beta, pi0, Pi, mu, sig2, ra, rs2, alpha, gamma
        log     % struct: n_states, loglik, alpha, gamma (traces)
    end

    methods
        function obj = DhHdpHmm(cfg, rng)
            obj.cfg = cfg;
            obj.rng = rng;
            K = cfg.K;
            prior_sig2 = cfg.b0 / max(cfg.a0 - 1, 1e-3);
            prior_s2 = cfg.d0 / max(cfg.c0 - 1, 1e-3);
            obj.st = struct('beta', ones(1, K) / K, 'pi0', ones(1, K) / K, 'Pi', ones(K, K) / K, ...
                'mu', cfg.m0 * ones(1, K), 'sig2', prior_sig2 * ones(1, K), ...
                'ra', cfg.r0 * ones(1, K), 'rs2', prior_s2 * ones(1, K), ...
                'alpha', cfg.alpha, 'gamma', cfg.gamma);
            obj.log = struct('n_states', [], 'loglik', [], 'alpha', [], 'gamma', []);
        end

        % ------------------------------------------------------------ likelihoods
        function L = emission_loglik(obj, Y, W, Tt)
            % log p(y_t | z_t = k) -> N x T x K ; leaf (W, Tt) added at the last node
            s = obj.st;
            [N, T] = size(Y);
            K = obj.cfg.K;
            obs = ~isnan(Y);
            Yz = Y;
            Yz(~obs) = 0;
            mu = reshape(s.mu, 1, 1, K);
            sig2 = reshape(s.sig2, 1, 1, K);
            L = -0.5 * (log(2 * pi) + log(sig2)) - (Yz - mu) .^ 2 ./ (2 * sig2);
            L = L .* obs;
            if nargin > 2 && ~isempty(W)
                C = size(W, 2);
                ra = reshape(s.ra, 1, 1, K);
                rs2 = reshape(s.rs2, 1, 1, K);
                res = W - Tt .* ra;                                   % N x C x K
                Lleaf = -0.5 * C * (log(2 * pi) + log(rs2)) - sum(res .^ 2, 2) ./ (2 * rs2);
                L(:, T, :) = L(:, T, :) + reshape(Lleaf, N, 1, K);
            end
        end

        function msgs = forward(obj, logL)
            s = obj.st;
            [N, T, K] = size(logL);
            lik = exp(logL - max(logL, [], 3));
            msgs = zeros(N, T, K);
            a = s.pi0 .* reshape(lik(:, 1, :), N, K) + 1e-300;
            a = a ./ sum(a, 2);
            msgs(:, 1, :) = reshape(a, N, 1, K);
            for t = 2:T
                a = (a * s.Pi) .* reshape(lik(:, t, :), N, K) + 1e-300;
                a = a ./ sum(a, 2);
                msgs(:, t, :) = reshape(a, N, 1, K);
            end
        end

        % --------------------------------------------------------------- sampling
        function z = ffbs(obj, logL)
            s = obj.st;
            [N, T, K] = size(logL);
            msgs = obj.forward(logL);
            z = zeros(N, T);
            z(:, T) = dh_categorical(reshape(msgs(:, T, :), N, K), obj.rng.uniform(N));
            for t = T-1:-1:1
                p = reshape(msgs(:, t, :), N, K) .* s.Pi(:, z(:, t + 1))';
                z(:, t) = dh_categorical(p, obj.rng.uniform(N));
            end
        end

        function m = sample_tables(obj, n0, n)
            % CRT auxiliary counts, rows: [initial group; states 1..K]
            s = obj.st;
            K = obj.cfg.K;
            cnt = [n0(:)'; n];
            conc = s.alpha * s.beta(:);
            reps = reshape(cnt', [], 1);                % row-major order
            total = sum(reps);
            m = zeros((K + 1) * K, 1);
            if total > 0
                cvec = repelem(repmat(conc, K + 1, 1), reps);
                starts = repelem(cumsum(reps) - reps, reps);
                ivec = (0:total-1)' - starts;
                p = cvec ./ (cvec + ivec);
                u = obj.rng.uniform(total);
                owner = repelem((1:(K + 1) * K)', reps);
                m = accumarray(owner, double(u < p), [(K + 1) * K, 1]);
            end
            m = reshape(m, K, K + 1)';
        end

        function sample_emissions(obj, Y, z, W, Tt, Wt)
            % conjugate draws of (mu_k, sig2_k) (optional precision weights Wt) and leaf gains
            cfg = obj.cfg;
            K = cfg.K;
            obs = ~isnan(Y);
            yv = Y(obs);
            zv = z(obs);
            if nargin < 6 || isempty(Wt)
                wv = ones(size(yv));
            else
                wv = Wt(obs);
            end
            cnt = accumarray(zv(:), 1, [K, 1]);
            sw = accumarray(zv(:), wv(:), [K, 1]);
            swy = accumarray(zv(:), wv(:) .* yv(:), [K, 1]);
            swyy = accumarray(zv(:), wv(:) .* yv(:) .* yv(:), [K, 1]);
            for k = 1:K
                kn = cfg.k0 + sw(k);
                mn = (cfg.k0 * cfg.m0 + swy(k)) / kn;
                an = cfg.a0 + 0.5 * cnt(k);
                bn = cfg.b0 + 0.5 * max(cfg.k0 * cfg.m0 * cfg.m0 + swyy(k) - kn * mn * mn, 0);
                obj.st.sig2(k) = bn / obj.rng.gamma(an);
                obj.st.mu(k) = mn + sqrt(obj.st.sig2(k) / kn) * obj.rng.normal1();
            end
            if nargin > 3 && ~isempty(W)
                zl = z(:, end);
                C = size(W, 2);
                cnt = accumarray(zl, 1, [K, 1]) * C;
                stt = accumarray(zl, sum(Tt .* Tt, 2), [K, 1]);
                stw = accumarray(zl, sum(Tt .* W, 2), [K, 1]);
                sww = accumarray(zl, sum(W .* W, 2), [K, 1]);
                for k = 1:K
                    ln = cfg.l0 + stt(k);
                    rn = (cfg.l0 * cfg.r0 + stw(k)) / ln;
                    cn = cfg.c0 + 0.5 * cnt(k);
                    dn = cfg.d0 + 0.5 * max(sww(k) + cfg.l0 * cfg.r0 ^ 2 - ln * rn * rn, 0);
                    obj.st.rs2(k) = dn / obj.rng.gamma(cn);
                    obj.st.ra(k) = rn + sqrt(obj.st.rs2(k) / ln) * obj.rng.normal1();
                end
            end
        end

        function sample_hyper(obj, n0, n, m)
            cfg = obj.cfg;
            cnt = [n0(:)'; n];
            nr = sum(cnt, 2);
            mtot = sum(m(:));
            sum_logw = 0;
            sum_s = 0;
            for r = 1:numel(nr)
                if nr(r) > 0
                    w = obj.rng.beta(obj.st.alpha + 1, nr(r));
                    sum_logw = sum_logw + log(max(w, 1e-300));
                    if obj.rng.uniform1() < nr(r) / (nr(r) + obj.st.alpha)
                        sum_s = sum_s + 1;
                    end
                end
            end
            shape = cfg.a_alpha + mtot - sum_s;
            rate = cfg.b_alpha - sum_logw;
            obj.st.alpha = obj.rng.gamma(shape) / rate;
            kbar = nnz(sum(m, 1) > 0);
            if mtot > 0
                eta = obj.rng.beta(obj.st.gamma + 1, mtot);
                rate = cfg.b_gamma - log(max(eta, 1e-300));
                odds = (cfg.a_gamma + kbar - 1) / (mtot * rate);
                pi_eta = odds / (1 + odds);
                if obj.rng.uniform1() < pi_eta
                    shape = cfg.a_gamma + kbar;
                else
                    shape = cfg.a_gamma + kbar - 1;
                end
                obj.st.gamma = obj.rng.gamma(max(shape, 1e-3)) / rate;
            end
        end

        function z = sweep(obj, Y, W, Tt)
            % One blocked Gibbs sweep over N independent chains.
            if nargin < 3, W = []; Tt = []; end
            K = obj.cfg.K;
            logL = obj.emission_loglik(Y, W, Tt);
            z = obj.ffbs(logL);
            [n0, n] = DhHdpHmm.counts(z, K);
            m = obj.sample_tables(n0, n);
            obj.st.beta = obj.rng.dirichlet(obj.st.gamma / K + sum(m, 1));
            obj.st.pi0 = obj.rng.dirichlet(obj.st.alpha * obj.st.beta + n0);
            for j = 1:K
                obj.st.Pi(j, :) = obj.rng.dirichlet(obj.st.alpha * obj.st.beta + n(j, :));
            end
            obj.sample_emissions(Y, z, W, Tt);
            if obj.cfg.resample_hyper
                obj.sample_hyper(n0, n, m);
            end
            obj.record(logL, z);
        end

        function path = sweep_shared_collapsed(obj, Y, path, Wt)
            % Blocked sweep for ONE chain observed by every row of Y (node blocks
            % re-assigned with the collapsed conditional of Eq. (4)-(10)); Wt are
            % precision weights: y_jt ~ N(mu, sig2 / Wt_jt).
            cfg = obj.cfg;
            K = cfg.K;
            [J, T] = size(Y);
            if nargin < 4 || isempty(Wt)
                Wt = ones(J, T);
            end
            path = path(:)';
            blk = [J * ones(1, T); sum(Wt, 1); sum(Wt .* Y, 1); sum(Wt .* Y .* Y, 1); sum(log(Wt), 1)];
            acc = zeros(5, K);                     % n, sw, swy, swyy, slogw per state
            for t = 1:T
                acc(:, path(t)) = acc(:, path(t)) + blk(:, t);
            end
            logPi = log(obj.st.Pi + 1e-300);
            logpi0 = log(obj.st.pi0 + 1e-300);
            for t = 1:T
                acc(:, path(t)) = acc(:, path(t)) - blk(:, t);
                lp = zeros(1, K);
                for k = 1:K
                    a1 = acc(:, k) + blk(:, t);
                    a2 = acc(:, k);
                    ev = dh_nig_log_evidence_w(a1(1), a1(2), a1(3), a1(4), a1(5), cfg.m0, cfg.k0, cfg.a0, cfg.b0) - ...
                         dh_nig_log_evidence_w(a2(1), a2(2), a2(3), a2(4), a2(5), cfg.m0, cfg.k0, cfg.a0, cfg.b0);
                    if t == 1
                        tr = logpi0(k);
                    else
                        tr = logPi(path(t - 1), k);
                    end
                    if t < T
                        tr = tr + logPi(k, path(t + 1));
                    end
                    lp(k) = tr + ev;
                end
                w = exp(lp - max(lp));
                k_new = dh_categorical(w, obj.rng.uniform(1));
                path(t) = k_new;
                acc(:, k_new) = acc(:, k_new) + blk(:, t);
            end
            z = repmat(path, J, 1);
            [n0, n] = DhHdpHmm.counts(path, K);
            m = obj.sample_tables(n0, n);
            obj.st.beta = obj.rng.dirichlet(obj.st.gamma / K + sum(m, 1));
            obj.st.pi0 = obj.rng.dirichlet(obj.st.alpha * obj.st.beta + n0);
            for j = 1:K
                obj.st.Pi(j, :) = obj.rng.dirichlet(obj.st.alpha * obj.st.beta + n(j, :));
            end
            obj.sample_emissions(Y, z, [], [], Wt);
            if cfg.resample_hyper
                obj.sample_hyper(n0, n, m);
            end
            sig2 = obj.st.sig2(z) ./ Wt;
            mu = obj.st.mu(z);
            obj.log.n_states(end + 1) = numel(unique(path));
            obj.log.loglik(end + 1) = sum(sum(-0.5 * (log(2 * pi) + log(sig2)) - (Y - mu) .^ 2 ./ (2 * sig2)));
            obj.log.alpha(end + 1) = obj.st.alpha;
            obj.log.gamma(end + 1) = obj.st.gamma;
        end

        function record(obj, logL, z)
            [N, T, K] = size(logL);
            idx = sub2ind([N, T, K], repmat((1:N)', 1, T), repmat(1:T, N, 1), z);
            obj.log.n_states(end + 1) = numel(unique(z(:)));
            obj.log.loglik(end + 1) = sum(logL(idx(:)));
            obj.log.alpha(end + 1) = obj.st.alpha;
            obj.log.gamma(end + 1) = obj.st.gamma;
        end

        % --------------------------------------------------------- initialisation
        function init_params_from_assignment(obj, Y, z, W, Tt)
            cfg = obj.cfg;
            K = cfg.K;
            obs = ~isnan(Y);
            for k = 1:K
                sel = obs & (z == k);
                nk = nnz(sel);
                if nk > 0
                    yk = Y(sel);
                    kn = cfg.k0 + nk;
                    obj.st.mu(k) = (cfg.k0 * cfg.m0 + sum(yk)) / kn;
                    ss = sum((yk - mean(yk)) .^ 2);
                    obj.st.sig2(k) = (cfg.b0 + 0.5 * ss) / (cfg.a0 + 0.5 * nk - 1 + 1e-12);
                end
            end
            if nargin > 3 && ~isempty(W)
                zl = z(:, end);
                for k = 1:K
                    sel = zl == k;
                    if any(sel)
                        t = reshape(Tt(sel, :)', [], 1);
                        w = reshape(W(sel, :)', [], 1);
                        ln = cfg.l0 + t' * t;
                        obj.st.ra(k) = (cfg.l0 * cfg.r0 + t' * w) / ln;
                        res = w - obj.st.ra(k) * t;
                        obj.st.rs2(k) = (cfg.d0 + 0.5 * (res' * res)) / (cfg.c0 + 0.5 * numel(w) - 1);
                    end
                end
            end
            [n0, n] = DhHdpHmm.counts(z, K);
            obj.st.pi0 = (n0 + 1) / sum(n0 + 1);
            obj.st.Pi = (n + 1) ./ sum(n + 1, 2);
            used = accumarray(z(:), 1, [K, 1])';
            obj.st.beta = (used + obj.st.gamma / K) / sum(used + obj.st.gamma / K);
        end

        function z_new = crp_seat(obj, y_new, Y_old, z_old)
            % Seat new observations one by one with the CRP conditionals (Eq. (7)-(10)).
            cfg = obj.cfg;
            K = cfg.K;
            obs = ~isnan(Y_old);
            zo = z_old(obs);
            yo = Y_old(obs);
            cnt = accumarray(zo(:), 1, [K, 1])';
            sy = accumarray(zo(:), yo(:), [K, 1])';
            prior_var = cfg.b0 / max(cfg.a0 - 1, 1e-3);
            z_new = zeros(1, numel(y_new));
            for i = 1:numel(y_new)
                x = y_new(i);
                ntot = sum(cnt);
                w = zeros(1, K);
                occ = cnt > 0;
                kn = cfg.k0 + cnt;
                mk = (cfg.k0 * cfg.m0 + sy) ./ kn;
                vk = obj.st.sig2 .* (1 + 1 ./ kn);
                w(occ) = cnt(occ) / (ntot + obj.st.alpha) .* exp(-0.5 * (x - mk(occ)) .^ 2 ./ vk(occ)) ...
                         ./ sqrt(vk(occ));
                free = find(~occ, 1);
                if ~isempty(free)
                    v0 = prior_var * (1 + 1 / cfg.k0);
                    w(free) = obj.st.alpha / (ntot + obj.st.alpha) * exp(-0.5 * (x - cfg.m0) ^ 2 / v0) / sqrt(v0);
                end
                if sum(w) <= 0
                    [~, kk] = min(abs(mk - x));
                    w(kk) = 1;
                end
                k = dh_categorical(w, obj.rng.uniform(1));
                z_new(i) = k;
                cnt(k) = cnt(k) + 1;
                sy(k) = sy(k) + x;
            end
        end

        function s = snapshot(obj)
            s = obj.st;
        end
    end

    methods (Static)
        function [n0, n] = counts(z, K)
            n0 = accumarray(z(:, 1), 1, [K, 1])';
            if size(z, 2) > 1
                a = z(:, 1:end-1);
                b = z(:, 2:end);
                n = accumarray([a(:), b(:)], 1, [K, K]);
            else
                n = zeros(K, K);
            end
        end
    end
end
