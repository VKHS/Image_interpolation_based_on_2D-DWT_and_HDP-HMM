function v = dh_log_stirling1(n, m)
%DH_LOG_STIRLING1 log of the unsigned Stirling number of the first kind s(n, m).
%   Gamma(x + n) / Gamma(x) = sum_m s(n, m) x^m (table counts of the Chinese restaurant process).
if n == 0 && m == 0
    v = 0;
    return;
end
if n == 0 || m == 0 || m > n
    v = -Inf;
    return;
end
tab = zeros(n + 1, n + 1);
tab(1, 1) = 1;
for i = 1:n
    for j = 1:i
        tab(i + 1, j + 1) = tab(i, j) + (i - 1) * tab(i, j + 1);
    end
end
v = log(tab(n + 1, m + 1));
end
