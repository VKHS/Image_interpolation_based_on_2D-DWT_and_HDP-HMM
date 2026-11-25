function e = dh_nig_log_evidence(n, sy, syy, m0, k0, a0, b0)
%DH_NIG_LOG_EVIDENCE log p(y_1..y_n) under the Normal-Inverse-Gamma base measure.
if n <= 0
    e = 0;
    return;
end
ybar = sy / n;
ss = max(syy - n * ybar * ybar, 0);
kn = k0 + n;
an = a0 + 0.5 * n;
bn = b0 + 0.5 * ss + k0 * n * (ybar - m0) ^ 2 / (2 * kn);
e = gammaln(an) - gammaln(a0) + a0 * log(b0) - an * log(bn) + 0.5 * log(k0 / kn) - 0.5 * n * log(2 * pi);
end
