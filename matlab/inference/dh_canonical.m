function lab = dh_canonical(z)
%DH_CANONICAL Relabel states by order of first appearance (0-based restricted growth string).
z = z(:)';
lab = zeros(size(z));
seen = [];
for t = 1:numel(z)
    k = find(seen == z(t), 1);
    if isempty(k)
        seen(end + 1) = z(t); %#ok<AGROW>
        k = numel(seen);
    end
    lab(t) = k - 1;
end
end
