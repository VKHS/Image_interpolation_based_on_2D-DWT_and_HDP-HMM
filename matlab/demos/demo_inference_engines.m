%DEMO_INFERENCE_ENGINES Exact posterior, EM + BIC and SVA of the filter learner on the fold-A gallery.
%   >> cd matlab; setup_paths; demo_inference_engines
%   Builds the 30 LR-HR pairs of fold A (the gallery of the fold-A test images, drawn from the
%   other folds), fits the highest-PSNR filter of every pair from the Daub-8 start, and infers the
%   shared frequency chain three ways (docs/14_inference_engines.md):
%     1. exact posterior by enumerating the Bell(7) = 877 partitions of the bins
%        (weak limit K = 12 and exact HDP; alpha, gamma ~ Gamma(1,1) integrated on a grid);
%     2. Baum-Welch EM with the number of states chosen by BIC (six restarts per K);
%     3. the global minimum of the small-variance-asymptotics objective.
cfg = dh_filter_learning_config();
prior = cfg.hdp;
pairs = dh_datasets('gallery', dh_datasets('training_for', 'A'), 30, 128, 7);
c0 = dh_filters('daub8', cfg.half_length);
J = numel(pairs);
Y = zeros(J, 7);
V = zeros(J, 7);
for j = 1:J
    [c, ~, cv] = dh_lm_fit(pairs{j}{1}, pairs{j}{2}, c0, cfg.lm_iters, cfg.mode);
    a = dh_filters('amp', c) / sqrt(2);
    Y(j, :) = a(2:end);
    V(j, :) = max(diag(cv)' / 2, 1e-300);
end
P = dh_inf_problem(Y, median(V(:)) ./ V, prior);

fprintf('\n1. exact posterior (877 partitions)\n');
for model = {'weak-limit', 'hdp'}
    t0 = tic;
    ex = dh_exact_posterior(P, 'model', model{1});
    [w, o] = sort(ex.weights, 'descend');
    fprintf('   %-10s  log p(Y) = %.3f   alpha = %.2f   gamma = %.2f   (%.1f s)\n', model{1}, ...
            ex.log_evidence, ex.alpha(1), ex.gamma(1), toc(t0));
    for i = 1:3
        fprintf('      P = %.4f  partition %s\n', w(i), mat2str(ex.partitions(o(i), :) + 1));
    end
    fprintf('      amplitudes  %s\n      s.d.        %s\n', mat2str(ex.amp_mean, 5), mat2str(ex.amp_sd, 3));
end

fprintf('\n2. EM + BIC\n');
rng = DhRng(2022);
best = [];
for K = 1:7
    fk = [];
    for rep = 1:(1 + 5 * (K > 1))
        f = dh_em_fit(P, K, rng);
        if isempty(fk) || f.objective > fk.objective, fk = f; end
    end
    p = (K - 1) + K * (K - 1) + 2 * K;
    bic = -2 * fk.loglik + p * log(J * 7);
    fprintf('   K = %d   log-likelihood %9.2f   BIC %9.2f\n', K, fk.loglik, bic);
    if isempty(best) || bic < best.bic
        best = fk;
        best.bic = bic;
    end
end
fprintf('   BIC chooses K = %d; means %s\n', best.K, mat2str(best.mu, 4));

fprintf('\n3. small-variance asymptotics, global minimum\n');
[lab, F] = dh_sva_exact(P);
fprintf('   partition %s   objective %.4g\n', mat2str(lab + 1), F);
