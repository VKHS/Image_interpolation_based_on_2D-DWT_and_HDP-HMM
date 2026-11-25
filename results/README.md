# Measured results

Written by [`python/scripts/run_experiments.py`](../python/scripts/run_experiments.py) (protocol in
[docs/06_experiments_and_ablation.md](../docs/06_experiments_and_ablation.md)). One row per test
image and configuration; metrics on the 8-bit output against the HR reference.

| File | Study | Rows | Key columns |
|---|---|---|---|
| `main_results.csv` | main comparison | 16 images × 7 methods | `method` ∈ {nearest, bilinear, bicubic, lanczos3, wzp_db8, wzp_db8sym, proposed}; `PSNR, SSIM, FSIM, EPSNR, EPSNR_LH, EPSNR_HL, EPSNR_HH`; `seconds` (interpolation time, best of 2); `height, width` |
| `ablation.csv` | ablation study | 16 images × 12 variants | `variant` (A1 … A11); `PSNR, SSIM, EPSNR, EPSNR_LH, EPSNR_HL, EPSNR_HH` |
| `gallery_size.csv` | gallery size | 16 images × 8 sizes × 3 galleries × 3 learners | `J` ∈ {1, 2, 5, 10, 20, 30, 40, 50}; `seed` ∈ {7, 11, 13}; `learner` ∈ {HDP-HMM, HDP-HMM with equal pair weights, least squares}; `train_seconds`; `n_states` |
| `sweeps.csv` | sampling budget | 16 images × 4 budgets | `final_sweeps` ∈ {10, 100, 1,000, 10,000}; `train_seconds`; `n_states` |
| `degradation.csv` | degradation adaptivity | 16 images × 2 test degradations × 4 methods | `test_degradation` ∈ {bicubic, average}; `method` |

Every file has the columns `image` and `fold` (A–D, S). `results/cache/` (not versioned) holds the
trained models and interpolated images of a local run.
