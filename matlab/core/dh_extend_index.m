function idx = dh_extend_index(idx, n, mode)
%DH_EXTEND_INDEX Map 0-based indices outside 0..n-1 back into range.
%   'symmetric': half-sample symmetric (x(-1) = x(0), period 2n); 'periodic'.
switch mode
    case 'symmetric'
        idx = mod(idx, 2 * n);
        hi = idx >= n;
        idx(hi) = 2 * n - 1 - idx(hi);
    case 'periodic'
        idx = mod(idx, n);
    otherwise
        error('dh_extend_index:mode', 'unknown extension mode %s', mode);
end
end
