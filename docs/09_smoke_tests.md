# 9. Tests and smoke tests

```bash
python -m pytest python/tests -q          # 156 tests, about 3 min
```
```matlab
>> cd matlab; setup_paths; run_all_tests  % 14 test groups
```

The tests check each block against an independent truth — a closed form, a property that must
hold exactly, a numerical integral, a synthetic problem with a known answer — and the whole
pipeline end to end. They are grouped below by module; the name of every test states what it
checks.

## 9.1 Random numbers — `test_rng.py`

| Test | Check |
|---|---|
| `test_minstd_reference_value` | seed 1: the first output is 48271 and the 10,000th state is 399,268,537 (the published MINSTD check value) |
| `test_buffering_is_transparent` | 3 + 5 draws equal 8 draws at once, and 1 + 4,999 + 5,000 equal 10,000 across the 4,096-number jump-ahead blocks |
| `test_uniform_range_and_mean` | values in (0, 1), mean 0.5 ± 0.003 |
| `test_normal_moments` | Box–Muller normals: mean 0 ± 0.015, s.d. 1 ± 0.015 |
| `test_gamma_moments` | Marsaglia–Tsang gamma variates for shapes 0.3, 1, 2.5 and 30: mean and variance equal the shape |
| `test_dirichlet_and_beta` | Dir(1, 2, 7) rows sum to 1 with means 0.1, 0.2, 0.7; Dir(10⁻³, …) (weak-limit priors) stays finite; Beta(2, 6) has mean 0.25 |
| `test_categorical_inverse_cdf` | the inverse-CDF rule shared with MATLAB |

## 9.2 Filters — `test_filters.py`

| Test | Check |
|---|---|
| `test_daubechies8_orthonormal_and_vanishing_moments` | the spectral factorisation gives 16 taps, $`\sum h = \sqrt2`$, orthonormal even shifts, 8 vanishing moments of $`g`$ |
| `test_closed_form_magnitude_matches_time_domain_filter` | the closed-form $`\lvert H_8(\omega)\rvert`$ equals the FFT magnitude of the time-domain filter |
| `test_daub8_start_reproduces_the_paper_grid` | the symmetric start has exactly the Daub-8 magnitude at $`\pi k/8`$ and the 16-point grid of the article (DC at position 9, zero at $`-\pi`$) |
| `test_half_amplitude_roundtrip_and_symmetry` | random half filters round-trip through the amplitude samples to 1e-12; full filters are symmetric with a zero at π (type II) |
| `test_qmf_of_symmetric_filter_is_antisymmetric_highpass` | $`g`$ is antisymmetric, $`\sum g = 0`$ (highpass) and $`\sum_n (-1)^n g[n] = \sum_n h[n]`$ |

## 9.3 2D-DWT — `test_dwt.py`

| Test | Check |
|---|---|
| `test_haar_symmetric_and_db8_periodic_are_perfect_reconstruction` | one- and multi-level transforms reconstruct to 1e-9 |
| `test_symmetrised_daub8_is_near_perfect_reconstruction` | the symmetric start reconstructs with PSNR > 60 dB |
| `test_analysis_matrix_rows_and_orthogonality` | orthonormal rows for an orthonormal filter in periodic mode; rows of the lowpass matrix sum to $`\sqrt2`$ |
| `test_LH_responds_to_horizontal_edges` | a horizontal edge puts > 1000× more energy into LH than into HL, and conversely — the naming of the article |
| `test_wzp_preserves_constants_and_doubles_size` | WZP of a constant image is the same constant at twice the size |

## 9.4 Resizing and degradation — `test_resize_and_degradation.py`

| Test | Check |
|---|---|
| `test_bicubic_downscale_weights_match_matlab_contributions` | the antialiased bicubic ↓2 weights equal MATLAB's (−0.01172, −0.03516, 0.11328, 0.43359, …) and rows sum to 1 |
| `test_upscale_preserves_constants_and_border_folding` | ↑2 keeps constants; border contributions fold onto the edge pixel as in MATLAB |
| `test_degradation_models` | 2×2 average and bicubic LR images are 8-bit integers of the right size |
| `test_round_half_up_is_matlab_round` | 0.5 → 1, 1.5 → 2, 2.5 → 3 (MATLAB `round`, not banker's rounding) |

## 9.5 Trans-band computation — `test_transband.py`

| Test | Check |
|---|---|
| `test_level0_positions_are_quarter_offsets` | level-0 samples at $`p/2 - 1/4`$ (centred) or $`p/2`$ (grid) |
| `test_spline_reproduces_cubics` | the not-a-knot spline matrix is exact on cubic polynomials |
| `test_cpcf_reproduces_linear_and_quadratic_data` | the curvature-preserving fit is exact on lines and on parabolas |
| `test_cpcf_has_no_overshoot_at_a_step_but_keeps_hill_curvature` | no value outside the data range at a step; at a hill top the fill stays above the chord (curvature kept) and below the peak; minmod rule |
| `test_orientation_rules_and_sizes` | LH = spline row-wise + CPCF column-wise, HL transposed, HH spline², level-0 size |

## 9.6 HDP-HMM — `test_hdphmm.py`

| Test | Check |
|---|---|
| `test_sampler_recovers_states_and_means` | on synthetic two-state chains the blocked sampler with K = 12 occupies 2–4 states, recovers the means −1 and 2 within 0.1, and labels > 97 % of the nodes correctly |
| `test_ffbs_is_exact_for_separated_emissions` | with well-separated emissions FFBS returns the true paths |
| `test_crt_tables_are_bounded_by_customers` | 1 ≤ tables ≤ customers for every occupied restaurant, 0 otherwise |
| `test_crp_seating_matches_equation_9_special_case` | with $`m_0 = 0`$, $`k_0 = 1`$ and unit variance, a point at the predictive mean $`n\bar x/(n+1)`$ of Eq. (9) joins the cluster; a point at −40 opens the first empty table (Eq. 10) |
| `test_shared_path_collapsed_sweep_ties_only_indistinguishable_nodes` | in the shared-path sampler equal values are tied to one state, distinct values get their own states, the state means match the data |
| `test_nig_evidence_matches_numerical_integration` | the closed-form NIG evidence equals a 2-D numerical integral |
| `test_weighted_evidence_reduces_to_unweighted_and_downweights_outliers` | unit weights give the unweighted evidence; an outlier with weight 10⁻⁴ barely lowers the evidence of a tight cluster |

## 9.7 Filter learning — `test_filter_learning.py`

| Test | Check |
|---|---|
| `test_jacobian_matches_finite_differences` | the exact Jacobian of the WZP reconstruction equals central differences |
| `test_lm_recovers_the_generating_filter` | on pairs generated by a known filter, Levenberg–Marquardt recovers it to 1e-7 with DC fixed at $`\sqrt2`$ |
| `test_hdp_hmm_posterior_filter_is_close_to_the_truth` | with noisy pairs the sequential HDP-HMM posterior is within 0.03 of the true amplitudes at every bin, and the two near-zero stopband bins are tied in one state |
| `test_pooled_least_squares_variant` | the least-squares learner of the ablation recovers the generating filter to 1e-6 from two pairs |

## 9.8 Inter-scale model — `test_interscale.py`

| Test | Check |
|---|---|
| `test_chain_observations_follow_the_quadtree` | the chain of level-1 coefficient (r, c) reads levels 3, 2, 1 at (r/4, c/4), (r/2, c/2), (r, c) |
| `test_children_and_parent_upsampling_are_consistent` | 2×2 children ordering and parent replication agree |
| `test_oracle_subbands_restore_the_hr_image` | with the true level-0 sub-bands the inverse DWT restores the HR image above 55 dB and 10 dB above WZP |
| `test_training_and_prediction_shapes` | training keeps the requested posterior samples; predicted bands, gains and shapes have level-0/level-1 sizes and are finite |

## 9.9 Metrics — `test_metrics.py`

| Test | Check |
|---|---|
| `test_psnr_known_value` | PSNR of a uniform error of 1 is $`20\log_{10}255`$ |
| `test_identity_and_monotonicity` | SSIM = FSIM = 1 for identical images; both decrease from a Gaussian blur of σ = 0.8 to σ = 1.6 |
| `test_phase_congruency_peaks_on_a_step` | phase congruency peaks at a step edge and is low in flat regions |
| `test_edge_mask_and_epsnr` | the Sobel mask marks the edge and nothing else; EPSNR of a known error on the edge |
| `test_conv2_same_is_matlab_aligned` | `conv2(..., 'same')` alignment for even kernels as in MATLAB (needed by FSIM) |

## 9.10 Pipeline smoke tests — `test_pipeline_smoke.py`

| Test | Check |
|---|---|
| `test_bundled_images_exist` | all 16 test images exist and have sizes divisible by 16 |
| `test_end_to_end_interpolation` | train on 4 pairs with `Config.fast()`, interpolate a crop of `coins`: right size, finite, 0…255, not worse than bicubic by more than 0.5 dB; `return_parts` exposes the three bands |
| `test_save_load_roundtrip` | `.mat` and `.npz` models reproduce the interpolation to 1e-9 |
| `test_training_is_reproducible` | the same seed gives the identical filter and state trace; another seed gives another sampler trace |
| `test_upscale_accepts_files_arrays_and_any_size` | `upscale` from file to file, for grey and colour arrays and sizes that are no multiple of 8, equals the model step by step |

## 9.11 MCMC diagnostics — `test_diagnostics.py`

| Test | Check |
|---|---|
| `test_autocorr_of_ar1_is_geometric` | the autocorrelation of an AR(1) chain with coefficient 0.8 is $`0.8^k`$ (40,000 draws, ±0.03) |
| `test_iat_of_ar1_matches_theory` | the integrated autocorrelation time with Sokal windowing is $`(1+\phi)/(1-\phi)`$ within 15 % for $`\phi = 0, 0.5, 0.9`$ |
| `test_ess_counts_independent_draws` | 8,000 independent draws give an ESS of 6,500–9,500; AR(1) chains with $`\phi = 0.9`$ less than 15 % of their length |
| `test_split_rhat_detects_disagreeing_chains` | $`\hat R`$ ≈ 1 for identical chains, > 1.1 when one chain is shifted or every chain drifts |
| `test_rank_normalisation_is_monotone_and_handles_ties` | rank normalisation keeps the order, gives ties one value and has mean 0 |
| `test_coassignment_is_label_invariant` | co-assignment probabilities of known paths; relabelling the states changes nothing |
| `test_summarize_fields` | posterior summary fields and values for standard normal draws |

## 9.12 Side examples — `test_side_examples.py`

| Test | Check |
|---|---|
| `test_bivariate_gibbs_is_ar1_with_coefficient_rho_squared` | the $`x`$-chain of the bivariate-normal Gibbs sampler has autocorrelation $`\rho^{2k}`$ and unit variance |
| `test_gmm_gibbs_recovers_separated_components` | the mixture sampler recovers the means ±2 |
| `test_label_errors` | matched Hamming error is zero for a relabelling; purity error is zero for a split state |
| `test_stick_breaking_weights` | GEM weights are non-negative, sum to at most 1, and their means are $`\frac{1}{1+\alpha}(\frac{\alpha}{1+\alpha})^{k-1}`$ |
| `test_crp_table_count_matches_expectation` | the mean number of CRP tables equals $`\sum_i \alpha/(\alpha+i-1)`$ |
| `test_crt_pmf_is_a_distribution_with_the_right_mean` | the Stirling-number pmf sums to 1 with mean $`\sum_i a/(a+i)`$; Bernoulli-sum draws have the same mean |
| `test_hdp_groups_share_the_atoms_of_g0` | HDP draws: shapes, normalisation |
| `test_weak_limit_prior_and_hdp_hmm_prior` | Dirichlet weak-limit weights are normalised; with large $`\alpha`$ the transition rows follow $`\beta`$ |
| `test_cascade_haar_and_daubechies` | the cascade algorithm gives the Haar box and Haar wavelet exactly; $`\int\varphi = 1`$ and $`\int\psi = 0`$ for Daub-4 and the symmetric start |
| `test_vanishing_moments_and_bank_transfer` | Daub-4 has four vanishing moments; Daub-8 has $`T(\omega) = 1`$; the alias term vanishes for the symmetric start too |
| `test_multilevel_1d_decomposition_shapes` | four-level 1-D Haar decomposition: sizes and energy preservation |
| `test_design_from_amplitudes_round_trip_and_kernel` | amplitudes → filter round trip; WZP kernel offsets ±3.75 and both phases summing to 1; Keys kernel values |
| `test_wzp_evaluator_matches_direct_wzp` | the basis-matrix evaluator of the PSNR landscapes equals direct WZP |
| `test_targets_shapes_and_range` | synthetic targets have the requested size and 8-bit range |
| `test_extended_images_are_bundled` | the ten extended images exist with sizes divisible by 16 |
| `test_mtf_of_the_hr_edge_and_of_bicubic` | the slanted-edge MTF starts at 1 and bicubic interpolation lowers MTF50 |
| `test_ramp_reproduction_and_noise_gain` | bicubic reproduces ramps exactly; the symmetric start leaves an alternating error; white-noise gains of bicubic (≈ 0.66) and of the start (≈ 1.0) |

## 9.13 Inference engines — `test_inference.py`, `test_synthetic_images.py`

| Test | Checks |
|---|---|
| `test_bell_numbers_and_stirling` | the partition enumeration gives Bell(1..7) = 1 … 877; unsigned Stirling numbers s(4, 2) = 11, s(5, 3) = 35 and Σₘ s(n, m) = n! |
| `test_partition_prior_is_normalised` | the franchise prior of a partition sums to one over all partitions (T = 4 and 7), weak limit and exact HDP |
| `test_weak_limit_prior_matches_monte_carlo` | K = 3, T = 3: the closed form equals the labelled-path probability with β integrated by 200,000 Monte Carlo draws |
| `test_weak_limit_converges_to_hdp` | K = 200,000 reproduces the exact-HDP prior to 10⁻⁴ |
| `test_exact_matches_direct_sum` | the enumerated posterior equals a direct sum over partitions (fixed α, γ) |
| `test_exact_amplitude_moments` | positive standard deviations, unit diagonal of the co-assignment matrix, a normalised number-of-states law |
| `test_partition_law_and_coassignment_match_sampling` | the exact partition law of a chain posterior matches 20,000 FFBS draws (TV < 0.03); the pairwise co-assignment equals the one of the law |
| `test_samplers_reach_their_exact_target` | each of the six samplers, 4,000 sweeps from seven states, is within TV 0.15 of its exact target and within 0.01 in amplitude |
| `test_checkpoint_resume_is_bit_identical` | an interrupted and resumed run of `gibbs-ffbs`, `split-merge` and `svi` equals the uninterrupted run |
| `test_em_objective_is_monotone` | the EM objective never decreases (K = 2, 3, 5) |
| `test_vb_elbo_is_monotone_and_memo_bound_holds` | the VB objective never decreases; the memoized bound stays below the exact log evidence |
| `test_surrogate_dirichlet_bound` | c_D(β) ≥ Σ log β for α = 1 (the surrogate of the memoized bound) |
| `test_sva_objective_decreases_to_a_local_minimum` | the SVA objective decreases, never undercuts the enumerated global minimum, and equals the objective of its partition |
| `test_point_engines_return_a_law` | EM, hard EM, SVA and SVI return a normalised law and seven amplitudes |
| `test_filter_learning_with_an_engine` | `learn_filter` with `engine="exact"` returns a finite filter and posterior amplitudes |
| `test_problem_rows_and_stats` | block statistics and the sub-problem of selected pairs |

Synthetic image data — `test_synthetic_images.py`:

| Test | Checks |
|---|---|
| `test_folds_are_well_formed` | gallery and test images of a synthetic fold never overlap; the mixed fold draws on all four families; 16 synthetic test images in all |
| `test_stored_images_are_reproduced_from_their_seed` | five of the PNGs in `data/synthetic/` equal the images their generators draw from the recorded seeds |
| `test_synthetic_fold_problem` | a synthetic gallery gives finite observations of the seven bins and positive precision weights |

## 9.14 Gibbs sampling, EM and stochastic processes — `test_stochastic.py`

35 tests of the package behind chapters 16–18. They need a C compiler and are skipped without one.

| Test | Checks |
|---|---|
| `test_elementary_functions_of_the_kernel` | exp, log, log-gamma and cosine of the C kernel against NumPy and SciPy at up to 20,001 points (relative error of exp below 4·10⁻¹⁶) |
| `test_kernel_is_bit_identical_for_every_compiler_and_optimisation` | the kernel compiled by GCC and Clang without and with optimisation gives the same bytes for all six samplers and EM |
| `test_no_result_depends_on_uninitialised_memory` | the same bytes when the compiler fills every uninitialised variable, and the C library all fresh memory, with a pattern (Sect. 19.3) |
| `test_messages_against_enumeration` | likelihood, state marginals and the most probable configuration of a forest of nine nodes equal the sums over all 3⁹ configurations, with and without regression leaves |
| `test_samplers_hit_the_exact_law` | five samplers, 120,000 sweeps on six nodes: total-variation distance to the exact law over the 203 partitions below 0.035, mean number of states within 0.05 |
| `test_reference_sweep_follows_the_kernel` | the NumPy version of the sweep visits the same states as the C kernel for 25 sweeps, blocked and sticky |
| `test_tempering_keeps_the_posterior` | the cold replica of parallel tempering has the exact mean number of states; every pair of neighbours swaps |
| `test_em_climbs_and_matches_the_reference_step` | EM never lowers its objective; one step of the kernel equals the NumPy step to 10⁻¹⁰ |
| `test_em_rate_is_the_autocorrelation_of_gibbs` | at a fixed point of EM the score vanishes, the observed information is symmetric and positive definite, and the largest eigenvalue of the EM rate matrix equals that of the lag-one matrix of the Gibbs sampler within 0.04 |
| `test_wald_covariance_holds_unseen_transitions_fixed` | on data that never show one of the transitions, the covariance of the EM estimate equals the inverse information of the other parameters, and the fit is reported as lying on the edge |
| `test_partition_chain_is_stationary_and_its_updates_reversible` | the 877 × 877 matrix of one sweep keeps the posterior; palindromic sweeps and split–merge moves satisfy detailed balance; the second eigenvalue of the iterative solver equals the one of the full spectrum |
| `test_partition_chain_functionals` | the variance constant from the Poisson equation equals the summed autocorrelations; hitting times satisfy their linear system; the mixing time is the first sweep below the threshold; annealing at temperature 1 returns the posterior |
| `test_process_likelihoods_against_enumeration` | the likelihoods of the semi-Markov, autoregressive and drifting processes equal the sum over all paths of five steps |
| `test_processes_know_their_own_law` (12 processes) | every process predicts its own data better than a fitted Gaussian and its state posterior is calibrated |
| `test_model_autocorrelation_and_losses` | the autocorrelation of a model matches a long simulation; the loss of an average of parameter sets never exceeds the average loss of the sets |
| `test_wavelet_tree_sample_is_an_exact_draw_of_the_model` | a synthetic image returns the drawn coefficients under the wavelet transform; true gains beat the Bayes estimate, which beats no details |
| `test_tree_layout_and_detail_loss` | parents and children of the quad-tree; the detail loss equals a ratio of two likelihoods; with one state tree and chains agree with the closed form |
| `test_simulated_states_follow_the_transition_matrix` | transition frequencies of simulated states |

## 9.15 Estimators and benchmark — `test_estimators.py`

| Test | Checks |
|---|---|
| `test_estimator_recovers_a_known_process` (3 models) | `GibbsHMM` with the sticky and the finite sampler and `EMHMM` with BIC find the four states of the process `persistent`: means within 0.2, fewer than 2 % wrong states on training and new data, a score within 0.03 nat of the truth; probabilities add up to one |
| `test_stuck_chains_are_left_out` | on the cyclic process a chain that starts from one state and never leaves it is named in `stuck_` and does not enter the average |
| `test_shapes_missing_values_and_seeds` | sequences of different length with missing values; the same seed gives the same states; wrong input raises an error that says why |
| `test_pseudo_count_keeps_unseen_transitions` | maximum likelihood sets an initial probability to zero, one pseudo-count does not, and it predicts new data better |
| `test_benchmark_scores_against_the_truth` | the generating process itself loses exactly nothing, one Gaussian loses more than 500 mnat, a learner from a file is loaded and scored |
| `test_stored_leaderboard_is_the_study` | the stored leaderboard contains the fourteen learners of chapter 17 on all twelve processes |

## 9.16 The reproduction check — `test_reproduce.py`

| Test | Checks |
|---|---|
| `test_values_are_compared_as_they_were_stored` | a value counts as identical when it rounds to the stored digits, also below 10⁻¹³⁰; a change of 0.1 % is reported as such; a value that is missing on one side only is a difference |
| `test_a_changed_table_is_noticed` | rows are found by their key in any order; a change of 10⁻⁴ exceeds the tolerance; a row that is not stored raises an error |
| `test_every_stored_result_has_been_recomputed` | the last complete run of `reproduce.py check --slow` ([Sect. 19.3](19_reproducibility.md#193-what-was-checked)) covers every stored file and found no difference beyond the tolerance |

## 9.17 The documentation — `test_docs.py`

| Test | Checks |
|---|---|
| `test_links_lead_somewhere` | every relative link, image and anchor of the Markdown files |
| `test_every_table_row_has_the_cells_of_its_header` | GitHub splits a table row at every bar, also inside formulas; a row with a cell too many breaks the table |
| `test_formulas_have_no_angle_brackets` | `<` and `>` in formulas reach GitHub's typesetter escaped and stop it |
| `test_every_moving_figure_is_drawn_and_shown` | every file in `docs/motion/` is drawn by `make_animations.py`, shown in chapter 20 and in one other chapter, repeats for ever and stays below 1 MB |

## 9.18 MATLAB

The MATLAB suite (`run_all_tests`, Sect. 8.4) repeats the property and smoke checks and adds the
golden-vector parity tests listed in [Sect. 4.8](04_implementation_details.md#48-python--matlab-parity):
every function is compared with the Python result, and the samplers sweep by sweep.
