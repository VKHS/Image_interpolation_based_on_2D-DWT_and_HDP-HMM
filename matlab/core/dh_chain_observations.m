function obs = dh_chain_observations(dec, o)
%DH_CHAIN_OBSERVATIONS Log-magnitudes (N x 3) of the coarse-to-fine chains, levels 3, 2, 1.
%   Chain i follows the quad-tree path of level-1 coefficient (r, c); chains are
%   listed in row-major order of (r, c), exactly as in python chain_observations.
B1 = dec.details{1}{o};
B2 = dec.details{2}{o};
B3 = dec.details{3}{o};
[n1, m1] = size(B1);
r = (0:n1-1)';
c = 0:m1-1;
y1 = log2(1 + abs(B1));
y2 = log2(1 + abs(B2(floor(r / 2) + 1, floor(c / 2) + 1)));
y3 = log2(1 + abs(B3(floor(r / 4) + 1, floor(c / 4) + 1)));
rm = @(A) reshape(A.', [], 1);   % row-major vectorisation
obs = [rm(y3), rm(y2), rm(y1)];
end
