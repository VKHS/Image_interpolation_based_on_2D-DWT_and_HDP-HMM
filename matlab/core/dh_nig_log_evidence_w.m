function e = dh_nig_log_evidence_w(n, sw, swy, swyy, slogw, m0, k0, a0, b0)
%DH_NIG_LOG_EVIDENCE_W Evidence of y_i ~ N(mu, sigma2 / w_i) under the NIG base measure.
%   Precision weights w_i fuse per-pair likelihoods of different reliability;
%   with w_i = 1 the value equals dh_nig_log_evidence.
if n <= 0
    e = 0;
    return;
end
kn = k0 + sw;
mn = (k0 * m0 + swy) / kn;
an = a0 + 0.5 * n;
bn = b0 + 0.5 * max(k0 * m0 * m0 + swyy - kn * mn * mn, 0);
e = 0.5 * slogw - 0.5 * n * log(2 * pi) + 0.5 * log(k0 / kn) + a0 * log(b0) - an * log(bn) ...
    + gammaln(an) - gammaln(a0);
end
