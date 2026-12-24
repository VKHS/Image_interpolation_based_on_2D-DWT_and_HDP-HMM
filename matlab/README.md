# MATLAB implementation

Function-by-function MATLAB counterpart of the Python package (base MATLAB, no toolboxes).

```matlab
>> cd matlab
>> setup_paths
>> demo_quickstart        % 2x interpolation of 'camera' with the bundled model
>> demo_walkthrough       % the algorithm step by step (Figs. 1-9 of the article)
>> demo_evaluate_all      % cross-validated evaluation of all test images
>> demo_gibbs_side_examples   % docs/10: Gibbs sampling side examples, FFBS vs single-site
>> demo_dirichlet_processes   % docs/11: stick breaking, CRP, CRT, weak limit, HDP-HMM prior
>> demo_wavelet_design        % docs/12: cascade, vanishing moments, coefficient design
>> demo_effect_gallery        % docs/13: the stages of the method on the extended images
>> demo_inference_engines     % docs/14: exact posterior of the filter learner, EM, small-variance asymptotics
>> demo_stochastic            % docs/16-17: the sampler as a Markov chain, Gibbs against EM on a sequence
>> run_all_tests          % parity with Python (golden vectors), properties, smoke test
```

```matlab
model = dh_load_model(fullfile(dh_datasets('root'), 'models', 'dwt_hdphmm_bicubic_x2.mat'));
lr = dh_image_utils('degrade', dh_datasets('load', 'rocket'));
y  = dh_image_utils('uint8range', dh_interpolate(model, lr));

pairs = dh_datasets('gallery', dh_datasets('training_for', 'A'), 30, 128, 7);
model = dh_train(pairs, dh_config(), true);          % dh_config('paper'): 10,000 sweeps per cycle
dh_save_model(model, 'my_model.mat');
```

| Folder | Contents |
|---|---|
| `core/` | random numbers (`DhRng`), filters, matrix 2D-DWT, imresize, trans-band computation, HDP-HMM (`DhHdpHmm`), filter learning, inter-scale model, training, interpolation, datasets, model files; MCMC diagnostics (`dh_mcmc_diagnostics`), Dirichlet-process and wavelet side examples (`dh_dp`, `dh_wavelet_tools`) |
| `inference/` | exact posterior of the filter learner by enumeration, Baum–Welch EM, small-variance asymptotics; forest sampler and EM for sequences and quad-trees (`dh_forest_*`), the sampler as a Markov chain (`dh_partition_chain`) |
| `metrics/` | PSNR, SSIM, phase congruency, FSIM, EPSNR and sub-band EPSNR |
| `baselines/` | nearest, bilinear, bicubic, Lanczos-3, Daub-8 wavelet zero padding |
| `demos/` | quick start, walkthrough, full evaluation; demos of chapters 10–17 (Gibbs sampling, Dirichlet processes, wavelet design, effect gallery, inference engines, stochastic processes) |
| `tests/` | `run_all_tests`, golden-vector parity tests (`golden/*.mat` written by `python/scripts/make_golden.py`), property tests, smoke test |

Python and MATLAB share the portable random number generator and its consumption order, so a
model trained in one language is the same model in the other, and the sampler tests compare
sweep by sweep. Full guide: [docs/08_matlab_guide.md](../docs/08_matlab_guide.md).
