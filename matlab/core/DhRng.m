classdef DhRng < handle
%DHRNG Portable, bit-reproducible random number generator (mirror of python rng.py).
%
%   r = DhRng(seed) creates a MINSTD (Park-Miller, a = 48271, m = 2^31-1)
%   generator.  Uniform blocks use the jump-ahead identity
%   x_{n+k} = (a^k mod m) * x_n mod m, evaluated exactly in double precision
%   by splitting the multiplier into 16-bit halves (all intermediates < 2^53).
%   The stream, the Box-Muller normals, the Marsaglia-Tsang gamma variates and
%   the Dirichlet/Beta draws are identical to the Python implementation, so the
%   Gibbs sampler follows the same sample path in both languages.
%
%   Methods: uniform(n), uniform1(), normal(n), normal1(), log_gamma(a),
%            gamma(a), beta(a, b), dirichlet(alpha)

    properties
        State   % current LCG state (integer-valued double in [1, m-1])
        Buf     % buffered uniforms (column)
        Pos     % number of buffered values already handed out
        NDrawn  % total number of uniforms handed out
    end

    properties (Constant)
        M = 2147483647;
        A = 48271;
        BLOCK = 4096;
    end

    methods
        function obj = DhRng(seed)
            if nargin < 1, seed = 2022; end
            s = mod(double(seed), DhRng.M);
            if s == 0, s = 1; end
            obj.State = s;
            obj.Buf = zeros(0, 1);
            obj.Pos = 0;
            obj.NDrawn = 0;
        end

        function out = generate(obj, n)
            P = DhRng.powers();
            out = zeros(n, 1);
            done = 0;
            while done < n
                b = min(DhRng.BLOCK, n - done);
                blk = DhRng.mulmod(P(1:b), obj.State);
                obj.State = blk(end);
                out(done+1:done+b) = blk / DhRng.M;
                done = done + b;
            end
        end

        function u = uniform(obj, n)
            if nargin < 2, n = 1; end
            n = double(n);
            if n <= 0
                u = zeros(0, 1);
                return;
            end
            avail = numel(obj.Buf) - obj.Pos;
            if avail < n
                fresh = obj.generate(max(n - avail, DhRng.BLOCK));
                obj.Buf = [obj.Buf(obj.Pos+1:end); fresh];
                obj.Pos = 0;
            end
            u = obj.Buf(obj.Pos+1:obj.Pos+n);
            obj.Pos = obj.Pos + n;
            obj.NDrawn = obj.NDrawn + n;
        end

        function u = uniform1(obj)
            u = obj.uniform(1);
        end

        function z = normal(obj, n)
            % Box-Muller with consecutive uniform pairs (u1, u2); sine branch discarded
            u = obj.uniform(2 * n);
            u1 = u(1:2:end);
            u2 = u(2:2:end);
            z = sqrt(-2 * log(u1)) .* cos(2 * pi * u2);
        end

        function z = normal1(obj)
            z = obj.normal(1);
        end

        function lg = log_gamma(obj, a)
            % log of one Gamma(a, 1) variate (Marsaglia-Tsang, boost for a < 1)
            if a <= 0
                error('DhRng:shape', 'gamma shape must be positive');
            end
            if a < 1
                lg = obj.log_gamma(a + 1);
                u = obj.uniform1();
                lg = lg + log(u) / a;
                return;
            end
            d = a - 1/3;
            c = 1 / sqrt(9 * d);
            while true
                x = obj.normal1();
                v = 1 + c * x;
                if v <= 0
                    continue;
                end
                v = v * v * v;
                u = obj.uniform1();
                if log(u) < 0.5 * x * x + d - d * v + d * log(v)
                    lg = log(d * v);
                    return;
                end
            end
        end

        function g = gamma(obj, a)
            g = exp(obj.log_gamma(a));
        end

        function b = beta(obj, a, bb)
            la = obj.log_gamma(a);
            lb = obj.log_gamma(bb);
            b = 1 / (1 + exp(lb - la));
        end

        function w = dirichlet(obj, alpha)
            alpha = max(double(alpha(:))', 1e-10);
            lg = zeros(1, numel(alpha));
            for k = 1:numel(alpha)
                lg(k) = obj.log_gamma(alpha(k));
            end
            lg = lg - max(lg);
            w = exp(lg);
            w = w / sum(w);
        end
    end

    methods (Static)
        function P = powers()
            persistent table
            if isempty(table)
                table = zeros(DhRng.BLOCK, 1);
                x = 1;
                for i = 1:DhRng.BLOCK
                    x = mod(x * DhRng.A, DhRng.M);   % x * A < 2^47: exact
                    table(i) = x;
                end
            end
            P = table;
        end

        function r = mulmod(a, b)
            % exact mod(a .* b, M) for integers 0 <= a, b < 2^31
            bh = floor(b / 65536);
            bl = b - bh * 65536;
            r = mod(a .* bh, DhRng.M);
            r = mod(r .* 65536 + a .* bl, DhRng.M);
        end
    end
end
