function tm = dh_franchise_terms(labels)
%DH_FRANCHISE_TERMS Table configurations of the Chinese restaurant franchise of one partition.
%   Restaurants: the initial distribution and one row per block; customers: the transitions of the
%   path.  Every cell (r, k) with n_rk customers has 1..n_rk tables; all configurations are listed.
lab = dh_canonical(labels);
k = max(lab) + 1;
cnt = zeros(k + 1, k);
cnt(1, lab(1) + 1) = 1;
for t = 2:numel(lab)
    cnt(1 + lab(t - 1) + 1, lab(t) + 1) = cnt(1 + lab(t - 1) + 1, lab(t) + 1) + 1;
end
[r, c] = find(cnt > 0);
nn = cnt(sub2ind(size(cnt), r, c));
combos = 1;                                     % rows: table counts of every cell
for i = 1:numel(nn)
    m = (1:nn(i))';
    combos = [repmat(combos, numel(m), 1), repelem(m, size(combos, 1), 1)];
end
combos = combos(:, 2:end);
C = size(combos, 1);
tm.k = k;
nr = sum(cnt, 2);
tm.n_rest = nr(nr > 0)';
tm.combos_m = sum(combos, 2);
tm.combos_logs = zeros(C, 1);
tm.combos_col = zeros(C, k);
for a = 1:C
    for i = 1:numel(nn)
        tm.combos_logs(a) = tm.combos_logs(a) + dh_log_stirling1(nn(i), combos(a, i));
        tm.combos_col(a, c(i)) = tm.combos_col(a, c(i)) + combos(a, i);
    end
end
end
