%DEMO_WALKTHROUGH Step-by-step tour of the algorithm on one test image (Figs. 1-9 of the paper).
%   1. LR-HR gallery and the two-state Daub-8 start (frequency domain)
%   2. sequential HDP-HMM learning of the filter bank
%   3. three-level 2D-DWT of the LR image with the learned filters (Fig. 1)
%   4. trans-band computation and inter-scale gains (Figs. 7-9)
%   5. inverse 2D-DWT with LL0 = 2 * LR (Fig. 2) and evaluation
%   >> cd matlab; setup_paths; demo_walkthrough

name = 'chelsea';
fold = dh_datasets('fold_of', name);
pairs = dh_datasets('gallery', dh_datasets('training_for', fold), 30, 128, 7);
cfg = dh_config();
model = dh_train(pairs, cfg, true);
fres = model.filter_result;

% --- 1-2: frequency-domain wavelet coefficients: Daub-8 start vs learned
figure('Name', 'Frequency-domain wavelet coefficients', 'Color', 'w');
q = 1:16;
stem(q, dh_filters('grid', fres.c_start), 'b', 'filled'); hold on;
stem(q + 0.15, dh_filters('grid', model.c), 'r', 'filled');
legend('Daub-8 start', 'HDP-HMM posterior'); xlabel('grid position (DC = 9)');
ylabel('|H|'); title('Two-state start and learned amplitude response'); grid on;

figure('Name', 'Gibbs traces', 'Color', 'w');
subplot(2, 1, 1); plot(fres.n_states_trace, 'k'); ylabel('occupied states'); grid on;
subplot(2, 1, 2); plot(fres.alpha_trace, 'b'); hold on; plot(fres.gamma_trace, 'r');
legend('\alpha', '\gamma'); xlabel('sweep'); grid on;

% --- 3: three-level decomposition of the LR image
hr = dh_datasets('load', name);
lr = dh_image_utils('degrade', hr);
dec = dh_wavedec2(lr, model.h, 3);
mosaic = dec.LL / max(dec.LL(:));
for j = 3:-1:1
    d = dec.details{j};
    nz = @(B) min(abs(B) / (prctile_simple(abs(B(:)), 99.5) + 1e-12), 1);
    mosaic = [mosaic, nz(d{1}); nz(d{2}), nz(d{3})]; %#ok<AGROW>
end
figure('Name', 'Three-level 2D-DWT of the LR image', 'Color', 'w');
imagesc(mosaic, [0 1]); axis image off; colormap(gray(256)); title('LL3 | LH (top right) | HL (bottom left) | HH');

% --- 4: trans-band shapes, gains and predicted level-0 sub-bands
[y, parts] = dh_interpolate(model, lr);
names = {'LH', 'HL', 'HH'};
figure('Name', 'Trans-band computation', 'Color', 'w');
for o = 1:3
    subplot(3, 3, o); imagesc(abs(dec.details{1}{o})); axis image off; title([names{o} '-1 (LR)']);
    subplot(3, 3, 3 + o); imagesc(abs(parts.shapes{o})); axis image off; title(['trans-band ' names{o} '-0']);
    subplot(3, 3, 6 + o); imagesc(parts.gains{o}); axis image off; colorbar; title([names{o} ' gain']);
end
colormap gray;

% --- 5: evaluation
y8 = dh_image_utils('uint8range', y);
yb = dh_image_utils('uint8range', dh_baseline('bicubic', lr));
ys = dh_image_utils('uint8range', dh_baseline('wzp_db8sym', lr));
fprintf('%s: bicubic %.2f dB | Daub-8 start %.2f dB | proposed %.2f dB (FSIM %.4f)\n', name, ...
        dh_psnr(hr, yb), dh_psnr(hr, ys), dh_psnr(hr, y8), dh_fsim(hr, y8));

function v = prctile_simple(x, p)
x = sort(x(:));
v = x(max(1, min(numel(x), round(p / 100 * numel(x)))));
end
