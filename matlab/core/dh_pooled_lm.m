function c = dh_pooled_lm(pairs, c0, cfg, n_iter)
%DH_POOLED_LM Least-squares filter over all pairs jointly (ablation baseline, no HDP).
%   Same parameterisation as dh_lm_fit (free amplitudes, DC held at sqrt(2)).
if nargin < 4, n_iter = 10; end
M = numel(c0);
Dinv = inv(dh_filters('dct', M));
A = dh_filters('amp', c0);
A(1) = sqrt(2);
lam = 1e-3;
E = total(A);
for it = 1:n_iter
    JTJ = zeros(M - 1);
    g = zeros(M - 1, 1);
    for j = 1:numel(pairs)
        [Yh, Jc] = dh_wzp_and_jacobian(pairs{j}{1}, (Dinv * A(:))', cfg.mode);
        Jm = Jc * Dinv(:, 2:end);
        r = pairs{j}{2}(:) - Yh(:);
        JTJ = JTJ + Jm' * Jm;
        g = g + Jm' * r;
    end
    Dg = diag(diag(JTJ));
    improved = false;
    for trial = 1:12
        An = A;
        An(2:end) = An(2:end) + ((JTJ + lam * Dg) \ g)';
        En = total(An);
        if En < E
            A = An;
            E = En;
            lam = max(lam / 3, 1e-12);
            improved = true;
            break;
        end
        lam = lam * 4;
    end
    if ~improved
        break;
    end
end
c = (Dinv * A(:))';

    function e = total(AA)
        h = dh_filters('full', (Dinv * AA(:))');
        e = 0;
        for jj = 1:numel(pairs)
            rr = pairs{jj}{2} - dh_wzp(pairs{jj}{1}, h, cfg.mode);
            e = e + sum(rr(:) .^ 2);
        end
    end
end
