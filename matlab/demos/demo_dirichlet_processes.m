%DEMO_DIRICHLET_PROCESSES Dirichlet-process side examples of docs/11_dirichlet_processes.md.
%   Stick breaking, the Chinese restaurant process, the Chinese restaurant table distribution,
%   the weak-limit approximation and a prior draw of the HDP-HMM transition matrix.  The seeds
%   are those of python/scripts/figures_dp.py; both languages share the portable generator, so
%   the printed numbers can be compared with the chapter (values in brackets).
%   >> cd matlab; setup_paths; demo_dirichlet_processes

%% 1. stick breaking (Sect. 11.2)
fprintf('\n1. Stick breaking: pieces needed for 99 %% of the stick (200 draws per alpha)\n');
docs = [5.5 24.1 93.2];
alphas = [1 5 20];
for i = 1:numel(alphas)
    rng = DhRng(5);
    n99 = zeros(1, 200);
    for r = 1:200
        w = dh_dp('stick_breaking', alphas(i), 2000, rng);
        n99(r) = find(cumsum(w) >= 0.99, 1);
    end
    fprintf('   alpha = %4.1f: %6.1f pieces   [%.1f]\n', alphas(i), mean(n99), docs(i));
end

%% 2. Chinese restaurant process (Sect. 11.3)
[z, K] = dh_dp('crp', 500, 5, DhRng(11));
EK = dh_dp('expected_tables', 500, 5);
fprintf('\n2. CRP, 500 customers, alpha = 5: %d tables (E[K_500] = %.2f)   [30, 23.59]\n', K(end), EK(end));
sims = zeros(1, 600);
rng = DhRng(300);                            % one stream for all runs
for r = 1:600
    [~, Kr] = dh_dp('crp', 200, 2, rng);
    sims(r) = Kr(end);
end
p = dh_dp('crt_pmf', 200, 2);               % P(K_n = k) has the CRT form with a = alpha
[~, mode_k] = max(p);
fprintf('   n = 200, alpha = 2: exact mean %.2f, mode %d; 600 simulated restaurants: mean %.2f   [9.77, 9]\n', ...
        (0:200) * p(:), mode_k - 1, mean(sims));

%% 3. Chinese restaurant table distribution: step 3 of every sweep (Sect. 11.7)
fprintf('\n3. CRT(n, a): exact mean, sum_i a / (a + i), mean of 3,000 Bernoulli-sum draws\n');
cases = [10 1; 50 1; 50 10];
docs = [2.93 4.50 18.34];
for i = 1:3
    n = cases(i, 1); a = cases(i, 2);
    pm = dh_dp('crt_pmf', n, a);
    rng = DhRng(91);
    draws = zeros(1, 3000);
    for r = 1:3000
        draws(r) = dh_dp('crt_sample', n, a, rng);
    end
    fprintf('   n = %2d, a = %4.1f: %.3f  %.3f  %.3f   [%.2f]\n', n, a, (0:n) * pm(:), ...
            sum(a ./ (a + (0:n - 1))), mean(draws), docs(i));
end

%% 4. weak limit (Sect. 11.8)
fprintf('\n4. Weak limit, gamma = 3: prior weights above 1 %% (400 draws)\n');
Ks = [5 12 20 50];
docs = [4.50 6.79 7.62 8.61];
for i = 1:numel(Ks)
    rng = DhRng(83);
    cnt = zeros(1, 400);
    for r = 1:400
        cnt(r) = sum(dh_dp('weak_limit_weights', 3, Ks(i), rng) > 0.01);
    end
    fprintf('   K = %2d: %.2f   [%.2f]\n', Ks(i), mean(cnt), docs(i));
end
rng = DhRng(84);
cnt = zeros(1, 400);
for r = 1:400
    cnt(r) = sum(dh_dp('stick_breaking', 3, 400, rng) > 0.01);
end
fprintf('   GEM(gamma), untruncated: %.2f   [9.40]\n', mean(cnt));

%% 5. HDP-HMM prior (Sect. 11.9)
fprintf('\n5. HDP-HMM prior, K = 12: states holding 90 %% of beta, mean distance of the rows from beta\n');
for ag = [1 1; 20 1; 1 20; 20 20]'
    [beta, Pi] = dh_dp('hdp_hmm_prior', ag(1), ag(2), 12, DhRng(101));
    bs = sort(beta, 'descend');
    fprintf('   alpha = %4.1f, gamma = %4.1f: %2d states, mean |pi_j - beta|_1 = %.2f\n', ag(1), ag(2), ...
            find(cumsum(bs) >= 0.9, 1), mean(sum(abs(Pi - beta), 2)));
end

figure('Name', 'Dirichlet processes', 'Color', 'w');
subplot(1, 3, 1);
bar(sort(accumarray(z(:), 1), 'descend'));
title(sprintf('CRP: 500 customers, alpha = 5, %d tables', K(end)));
xlabel('table (sorted)'); ylabel('customers');
subplot(1, 3, 2);
histogram(sims, 0.5:1:25.5, 'Normalization', 'probability'); hold on;
plot(0:25, p(1:26), 'o-'); hold off;
title('K_{200}, alpha = 2: simulated vs exact'); xlabel('tables');
subplot(1, 3, 3);
imagesc(Pi, [0 1]); axis image; colorbar;
title('HDP-HMM prior draw, alpha = gamma = 20'); xlabel('next state'); ylabel('current state');
