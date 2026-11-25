function [c, E, cov] = dh_lm_fit(X, Y, c0, n_iter, mode, lam)
%DH_LM_FIT Highest-PSNR half filter for one LR-HR pair (Levenberg-Marquardt).
%   The free parameters are the amplitude samples A_1..A_{M-1}; the DC sample
%   is held at A_0 = sqrt(2) (normalised scaling filter, LL_0 = 2 * LR).
%   Returns the half filter, the SSE and the Gauss-Newton covariance of the
%   free amplitudes.  Mirror of python filter_learning.lm_fit.
if nargin < 4, n_iter = 8; end
if nargin < 5, mode = 'symmetric'; end
if nargin < 6, lam = 1e-3; end
c0 = c0(:)';
M = numel(c0);
Dinv = inv(dh_filters('dct', M));
A = dh_filters('amp', c0);
A(1) = sqrt(2);
to_c = @(AA) (Dinv * AA(:))';
c = to_c(A);
[Yh, Jc] = dh_wzp_and_jacobian(X, c, mode);
J = Jc * Dinv(:, 2:end);
r = Y(:) - Yh(:);
E = r' * r;
for it = 1:n_iter
    JTJ = J' * J;
    g = J' * r;
    Dg = diag(diag(JTJ));
    improved = false;
    for trial = 1:12
        delta = (JTJ + lam * Dg) \ g;
        An = A;
        An(2:end) = An(2:end) + delta';
        Yn = dh_wzp(X, dh_filters('full', to_c(An)), mode);
        rn = Y(:) - Yn(:);
        En = rn' * rn;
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
    c = to_c(A);
    [Yh, Jc] = dh_wzp_and_jacobian(X, c, mode);
    J = Jc * Dinv(:, 2:end);
    r = Y(:) - Yh(:);
end
sigma2 = E / max(numel(r) - (M - 1), 1);
cov = sigma2 * pinv(J' * J);
c = to_c(A);
end
