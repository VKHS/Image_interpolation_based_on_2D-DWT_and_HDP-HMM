function parts = dh_set_partitions(T)
%DH_SET_PARTITIONS All Bell(T) partitions of T ordered nodes as restricted growth strings.
%   parts(b, :) holds 0-based block labels; the order equals python inference.core.set_partitions.
persistent cache
if isempty(cache), cache = cell(1, 12); end
if T <= numel(cache) && ~isempty(cache{T})
    parts = cache{T};
    return;
end
parts = rec(0, 0, T);
cache{T} = parts;
end

function out = rec(prefix, mx, T)
if numel(prefix) == T
    out = prefix;
    return;
end
out = zeros(0, T);
for v = 0:mx + 1
    out = [out; rec([prefix, v], max(mx, v), T)]; %#ok<AGROW>
end
end
