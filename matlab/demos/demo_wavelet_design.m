%DEMO_WAVELET_DESIGN Wavelet decomposition and coefficient design (docs/12_wavelets_and_filter_design.md).
%   1. scaling functions and wavelets by the cascade algorithm, and the number of vanishing
%      moments read off the order of the zero of H at pi;
%   2. coefficient design: five sets of eight amplitude values, their filters, kernels and the
%      PSNR of wavelet zero padding on the fold-A test images (fold-A model);
%   3. ramp reproduction and white-noise gain of four interpolators (fold-S model);
%   4. distortion of the two-channel filter bank.
%   Values in brackets are the Python measurements quoted in the chapter.
%   >> cd matlab; setup_paths; demo_wavelet_design

root = dh_datasets('root');
modelA = dh_load_model(fullfile(root, 'models', 'dwt_hdphmm_bicubic_x2_foldA.mat'));
modelS = dh_load_model(fullfile(root, 'models', 'dwt_hdphmm_bicubic_x2.mat'));

%% 1. cascade algorithm and vanishing moments (Sects. 12.1-12.2)
names = {'Haar', 'Daub-2', 'Daub-4', 'Daub-8', 'Daub-8 symmetrised start', 'learned (fold A)'};
filters = {dh_filters('haar'), dh_daubechies_filter(2), dh_daubechies_filter(4), dh_daubechies_filter(8), ...
           dh_filters('full', dh_filters('daub8')), modelA.h};
docs = [1 2 4 8 1 1];
fprintf('\n1. Order of the zero of H(w) at w = pi (= vanishing moments of the wavelet)\n');
figure('Name', 'Cascade algorithm', 'Color', 'w');
for i = 1:numel(filters)
    [t, phi, psi] = dh_wavelet_tools('cascade', filters{i}, 8);
    fprintf('   %-26s %2d taps: slope %.2f   [%d]\n', names{i}, numel(filters{i}), ...
            dh_wavelet_tools('zero_order', filters{i}), docs(i));
    subplot(2, numel(filters), i); plot(t, phi); title(names{i}); xlim([0, max(t)]);
    subplot(2, numel(filters), numel(filters) + i); plot(t, psi); xlim([0, max(t)]);
end
subplot(2, numel(filters), 1); ylabel('\phi');
subplot(2, numel(filters), numel(filters) + 1); ylabel('\psi');

%% 2. coefficient design (Sect. 12.8)
a_start = dh_filters('amp', dh_filters('daub8')) / sqrt(2);
a_learn = dh_filters('amp', modelA.c) / sqrt(2);
designs = {'smooth roll-off', [1 0.97 0.85 0.62 0.38 0.18 0.06 0.01]; ...
           'Daub-8 symmetrised start', a_start; ...
           'brick wall at pi/2', [1 1 1 1 0.5 0 0 0]; ...
           'learned (fold A)', a_learn; ...
           'over-boosted', [1 1.03 1.15 1.6 1.05 0.15 0 0]};
docs = [31.803 33.291 33.193 33.739 33.298];
F = dh_datasets('folds');
test = F.A;
fprintf('\n2. Coefficient design: mean PSNR of WZP on the fold-A test images\n');
figure('Name', 'Coefficient design', 'Color', 'w');
x = linspace(-4, 4, 801);
for i = 1:size(designs, 1)
    h = dh_wavelet_tools('design', designs{i, 2});
    ps = zeros(1, numel(test));
    for j = 1:numel(test)
        hr = dh_datasets('load', test{j});
        y = dh_image_utils('uint8range', dh_wzp(dh_image_utils('degrade', hr), h));
        ps(j) = dh_psnr(hr, y);
    end
    fprintf('   %-26s %.3f dB   [%.3f]\n', designs{i, 1}, mean(ps), docs(i));
    [d, k] = dh_wavelet_tools('wzp_kernel', h);
    subplot(1, size(designs, 1), i);
    plot(x, dh_wavelet_tools('keys', x), 'Color', [0.6 0.6 0.6]); hold on;
    stem(d, k, 'filled'); hold off;
    title(sprintf('%s\n%.2f dB', designs{i, 1}, mean(ps))); xlabel('LR pixels');
end

%% 3. ramp reproduction and noise gain (Sect. 12.2, docs/13 Sect. 13.6)
interps = {'bicubic', @(a) dh_baseline('bicubic', a); ...
           'Lanczos-3', @(a) dh_baseline('lanczos3', a); ...
           'Daub-8 start (WZP)', @(a) dh_baseline('wzp_db8sym', a); ...
           'learned (WZP, fold S)', @(a) dh_wzp(a, modelS.h)};
docs = [0 0.0396 0.0187 0.0759; 0.657 0.803 1.001 1.631];
fprintf('\n3. Ramp of slope 1: max |error|;  white LR noise: output variance\n');
for i = 1:size(interps, 1)
    [~, ~, emax] = dh_wavelet_tools('ramp_error', interps{i, 2});
    g = dh_wavelet_tools('noise_gain', interps{i, 2});
    fprintf('   %-22s ramp %.4f [%.4f]   noise gain %.3f [%.3f]\n', interps{i, 1}, emax, docs(1, i), g, docs(2, i));
end

%% 4. filter-bank distortion (Sect. 12.10)
fprintf('\n4. Two-channel bank: max distortion T(w), max alias term\n');
for i = [1 4 5 6]
    [~, T, A] = dh_wavelet_tools('bank', filters{i});
    fprintf('   %-26s max T = %.3f, max |alias| = %.1e\n', names{i}, max(T), max(A));
end
