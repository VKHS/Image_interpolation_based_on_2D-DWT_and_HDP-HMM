function P = dh_inf_problem(Y, W, prior)
%DH_INF_PROBLEM Observations of the shared frequency chain (mirror of python inference/core.Problem).
%   P = dh_inf_problem(Y, W, prior): Y, W are J x T (amplitudes, precision weights); prior is an
%   HDP-HMM configuration (dh_hdphmm_config) with fields K, m0, k0, a0, b0, a_alpha, b_alpha,
%   a_gamma, b_gamma.  The per-bin block statistics n, sw, swy, swyy, slw (1 x T) are stored.
P.Y = double(Y);
P.W = double(W);
P.prior = prior;
[P.J, P.T] = size(P.Y);
P.n = repmat(P.J, 1, P.T);
P.sw = sum(P.W, 1);
P.swy = sum(P.W .* P.Y, 1);
P.swyy = sum(P.W .* P.Y .* P.Y, 1);
P.slw = sum(log(P.W), 1);
end
