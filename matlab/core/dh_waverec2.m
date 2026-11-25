function X = dh_waverec2(dec, h, mode)
%DH_WAVEREC2 Inverse of DH_WAVEDEC2.
if nargin < 3, mode = 'symmetric'; end
X = dec.LL;
for j = numel(dec.details):-1:1
    d = dec.details{j};
    X = dh_idwt2(X, d{1}, d{2}, d{3}, h, mode);
end
end
