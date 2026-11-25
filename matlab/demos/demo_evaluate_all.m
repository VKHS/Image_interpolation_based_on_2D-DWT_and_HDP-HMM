%DEMO_EVALUATE_ALL Cross-validated evaluation on all bundled test images (Table 2 protocol).
%   4-fold split of the natural images (a test image never enters its own
%   gallery), synthetic charts tested with a gallery from all natural images.
%   Prints PSNR / SSIM / FSIM / EPSNR for the baselines and the proposed method
%   and writes results/matlab_results.csv.
%   >> cd matlab; setup_paths; demo_evaluate_all

methods = {'bicubic', 'lanczos3', 'wzp_db8sym', 'proposed'};
folds = {'A', 'B', 'C', 'D', 'S'};
F = dh_datasets('folds');
rows = {};
for fi = 1:numel(folds)
    fold = folds{fi};
    pairs = dh_datasets('gallery', dh_datasets('training_for', fold), 30, 128, 7);
    model = dh_train(pairs, dh_config());
    if strcmp(fold, 'S')
        tests = dh_datasets('synthetic');
    else
        tests = F.(fold);
    end
    for t = 1:numel(tests)
        hr = dh_datasets('load', tests{t});
        lr = dh_image_utils('degrade', hr);
        for m = 1:numel(methods)
            if strcmp(methods{m}, 'proposed')
                y = dh_interpolate(model, lr);
            else
                y = dh_baseline(methods{m}, lr);
            end
            y = dh_image_utils('uint8range', y);
            r = {tests{t}, methods{m}, dh_psnr(hr, y), dh_ssim(hr, y), dh_fsim(hr, y), ...
                 dh_edge_metrics('epsnr', hr, y)};
            rows(end + 1, :) = r; %#ok<AGROW>
            fprintf('%-10s %-11s PSNR %6.2f  SSIM %.4f  FSIM %.4f  EPSNR %6.2f\n', r{:});
        end
    end
end
T = cell2table(rows, 'VariableNames', {'image', 'method', 'PSNR', 'SSIM', 'FSIM', 'EPSNR'});
out = fullfile(dh_datasets('root'), 'results', 'matlab_results.csv');
writetable(T, out);
fprintf('\nwritten %s\n', out);
