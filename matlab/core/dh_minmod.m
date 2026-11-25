function m = dh_minmod(a, b)
%DH_MINMOD minmod(a, b) = sign(a) min(|a|, |b|) if a b > 0, otherwise 0.
m = sign(a) .* min(abs(a), abs(b));
m(a .* b <= 0) = 0;
end
