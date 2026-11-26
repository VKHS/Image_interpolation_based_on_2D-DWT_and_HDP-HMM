%DEMO_EFFECT_GALLERY The method on ten images it never saw (docs/13_effect_gallery.md).
%   Every extended test image is degraded (bicubic, factor 2) and interpolated with the bundled
%   model (trained on the fourteen photographs of folds A-D only).  The stages of the method are
%   measured separately: bicubic -> WZP with the Daub-8 start -> WZP with the learned filter ->
%   + inter-scale details (the proposed method) -> + true level-0 sub-bands (oracle).
%   The PSNR values should agree with results/extended_stages.csv.
%   >> cd matlab; setup_paths; demo_effect_gallery

root = dh_datasets('root');
model = dh_load_model(fullfile(root, 'models', 'dwt_hdphmm_bicubic_x2.mat'));
oracle = model;
oracle.interscale.cfg.gain_model = 'oracle';
u8 = @(x) dh_image_utils('uint8range', x);
names = dh_datasets('extended');

fprintf('\nPSNR (dB) and gain over bicubic, LR rounded to 8 bits\n');
fprintf('%-14s %8s %9s %9s %9s %9s\n', 'image', 'bicubic', 'start', 'learned', 'proposed', 'oracle');
res = zeros(numel(names), 5);
for i = 1:numel(names)
    hr = dh_datasets('load', names{i});
    lr = dh_image_utils('degrade', hr);
    outs = {u8(dh_baseline('bicubic', lr)), u8(dh_baseline('wzp_db8sym', lr)), u8(dh_wzp(lr, model.h)), ...
            u8(dh_interpolate(model, lr)), u8(dh_interpolate(oracle, lr, hr))};
    for j = 1:5
        res(i, j) = dh_psnr(hr, outs{j});
    end
    fprintf('%-14s %8.2f %+9.2f %+9.2f %+9.2f %+9.2f\n', names{i}, res(i, 1), res(i, 2:5) - res(i, 1));
end
fprintf('%-14s %8s %+9.2f %+9.2f %+9.2f %+9.2f\n', 'mean gain', '', mean(res(:, 2:5) - res(:, 1), 1));

% the cell control: is the loss caused by the LR rounding noise?
hr = dh_datasets('load', 'cell');
fprintf('\ncell: PSNR of bicubic / learned-filter WZP (output rounded to 8 bits)\n');
for quant = [true, false]
    lr = dh_image_utils('degrade', hr, 'bicubic', quant);
    fprintf('   LR %-9s  bicubic %.2f dB   learned %.2f dB\n', ...
            ternary(quant, 'rounded', 'float'), dh_psnr(hr, u8(dh_baseline('bicubic', lr))), ...
            dh_psnr(hr, u8(dh_wzp(lr, model.h))));
end
fprintf('   (docs/13: rounded 55.58 / 53.27, float 65.40 / 62.11)\n');

% one image in detail
name = 'gratings';
hr = dh_datasets('load', name);
lr = dh_image_utils('degrade', hr);
yb = u8(dh_baseline('bicubic', lr));
yp = u8(dh_interpolate(model, lr));
figure('Name', 'Effect gallery', 'Color', 'w');
r = 1:128; c = 321:512;
subplot(2, 2, 1); imagesc(hr(r, c), [0 255]); axis image off; title('HR');
subplot(2, 2, 2); imagesc(yb(r, c), [0 255]); axis image off; title(sprintf('bicubic %.2f dB', dh_psnr(hr, yb)));
subplot(2, 2, 3); imagesc(yp(r, c), [0 255]); axis image off; title(sprintf('proposed %.2f dB', dh_psnr(hr, yp)));
subplot(2, 2, 4); imagesc(yp(r, c) - yb(r, c), [-40 40]); axis image off; title('proposed - bicubic');
colormap(gray(256));

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end
