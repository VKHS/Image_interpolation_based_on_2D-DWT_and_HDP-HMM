function f = dh_fsim(ref, test)
%DH_FSIM Feature similarity index (Zhang et al. 2011) for grayscale images.
%   Phase congruency + Scharr gradient magnitude, T1 = 0.85, T2 = 160, images
%   averaged and down-sampled by F = max(1, round(min(rows, cols) / 256)).
Y1 = double(ref);
Y2 = double(test);
[rows, cols] = size(Y1);
F = max(1, floor(min(rows, cols) / 256 + 0.5));
if F > 1
    ker = ones(F) / (F * F);
    Y1 = conv2(Y1, ker, 'same');
    Y2 = conv2(Y2, ker, 'same');
    Y1 = Y1(1:F:end, 1:F:end);
    Y2 = Y2(1:F:end, 1:F:end);
end
PC1 = dh_phase_congruency(Y1);
PC2 = dh_phase_congruency(Y2);
dx = [3 0 -3; 10 0 -10; 3 0 -3] / 16;
dy = dx';
G1 = sqrt(conv2(Y1, dx, 'same') .^ 2 + conv2(Y1, dy, 'same') .^ 2);
G2 = sqrt(conv2(Y2, dx, 'same') .^ 2 + conv2(Y2, dy, 'same') .^ 2);
T1 = 0.85;
T2 = 160;
Spc = (2 * PC1 .* PC2 + T1) ./ (PC1 .^ 2 + PC2 .^ 2 + T1);
Sg = (2 * G1 .* G2 + T2) ./ (G1 .^ 2 + G2 .^ 2 + T2);
PCm = max(PC1, PC2);
f = sum(Spc(:) .* Sg(:) .* PCm(:)) / sum(PCm(:));
end
