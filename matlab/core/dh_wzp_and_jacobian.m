function [Yh, J] = dh_wzp_and_jacobian(X, c, mode)
%DH_WZP_AND_JACOBIAN Y_hat = A' (2X) A and its Jacobian w.r.t. the half filter c.
%   Columns of J follow MATLAB's column-major vectorisation of Y_hat.
if nargin < 3, mode = 'symmetric'; end
c = c(:)';
M = numel(c);
h = dh_filters('full', c);
R = 2 * size(X, 1);
C = 2 * size(X, 2);
Ar = dh_analysis_matrix(h, R, mode);
Ac = dh_analysis_matrix(h, C, mode);
X2 = 2 * double(X);
P = X2 * Ac;
Q = Ar' * X2;
Yh = Ar' * P;
J = zeros(R * C, M);
for m = 1:M
    e = zeros(1, M);
    e(m) = 1;
    hb = dh_filters('full', e);
    Br = dh_analysis_matrix(hb, R, mode);
    Bc = dh_analysis_matrix(hb, C, mode);
    Jm = Br' * P + Q * Bc;
    J(:, m) = Jm(:);
end
end
