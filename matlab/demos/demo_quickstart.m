%DEMO_QUICKSTART 2x interpolation of a bundled test image in a few lines.
%   Uses the pretrained model shipped in models/ (trained on 30 LR-HR pairs drawn
%   from the natural test images); set TRAIN = true to train a model here instead.
%   >> cd matlab; setup_paths; demo_quickstart

TRAIN = false;
root = dh_datasets('root');
if TRAIN
    names = dh_datasets('training_for', dh_datasets('fold_of', 'camera'));   % never the test image
    pairs = dh_datasets('gallery', names, 30, 128, 7);
    model = dh_train(pairs, dh_config(), true);
else
    model = dh_load_model(fullfile(root, 'models', 'dwt_hdphmm_bicubic_x2_foldA.mat'));
end

hr = dh_datasets('load', 'camera');                 % 512 x 512 reference
lr = dh_image_utils('degrade', hr, 'bicubic');       % 256 x 256 LR input
y = dh_image_utils('uint8range', dh_interpolate(model, lr));
yb = dh_image_utils('uint8range', dh_baseline('bicubic', lr));
fprintf('camera  bicubic: PSNR %.2f dB  SSIM %.4f\n', dh_psnr(hr, yb), dh_ssim(hr, yb));
fprintf('camera  proposed: PSNR %.2f dB  SSIM %.4f\n', dh_psnr(hr, y), dh_ssim(hr, y));

figure('Name', 'DWT + HDP-HMM interpolation', 'Color', 'w');
r = 120:250; c = 180:310;                            % zoom on the camera and the hand
show = @(im) imagesc(double(im), [0 255]);         % base MATLAB display (no toolbox)
subplot(1, 3, 1); show(kron(lr(61:125, 91:155), ones(2))); axis image off; title('LR (pixel replication)');
subplot(1, 3, 2); show(yb(r, c)); axis image off; title(sprintf('bicubic %.2f dB', dh_psnr(hr, yb)));
subplot(1, 3, 3); show(y(r, c)); axis image off; title(sprintf('proposed %.2f dB', dh_psnr(hr, y)));
colormap(gray(256));
