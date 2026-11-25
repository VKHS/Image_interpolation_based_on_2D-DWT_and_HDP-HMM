# Published results of the article

Tables 1–6 of A. Khalili Sadaghiani and B. Forouzandeh, "Image interpolation based on 2D-DWT and
HDP-HMM", *Pattern Analysis and Applications* 25:361–377 (2022), transcribed to CSV and checked
against the printed pages. These are the article's values on the article's 18 test images; the
measurements of this repository are in [`../results`](../results).

| File | Article | Columns |
|---|---|---|
| `table1_test_images.csv` | Table 1 — test images and sizes | `id, test_bench, size` |
| `table2_psnr_ssim_fsim.csv` | Table 2 — PSNR, SSIM, FSIM of 13 methods on 18 images | `image, method, PSNR, SSIM, FSIM` |
| `table3_epsnr.csv` | Table 3 — EPSNR of the LH, HL, HH sub-bands | `image, method, EPSNR_LH, EPSNR_HL, EPSNR_HH` |
| `table4_runtime_seconds.csv` | Table 4 — complexity comparison, run time in seconds (MATLAB 2018, Intel Core i3 2.0 GHz, 1 GB RAM) | `image, method, seconds` |
| `table5_gallery_size.csv` | Table 5 — PSNR and SSIM for galleries Ga.1–Ga.5 (10–50 pairs) | `image, gallery, n_pairs, PSNR, SSIM` |
| `table6_learning_time.csv` | Table 6 — learning time per gallery | `image, gallery, n_pairs, printed, seconds` |

Methods (columns of Tables 2–4, in the article's order): NEDI (2001), LAZA (2002), DFDF (2002),
ICBI (2008), INEDI (2008), RLLR (2011), IGBLP (2014), EGTSA (2016), HBE (2017), ACTB (2018),
EBMS (2019), IGCB (2020), Proposed (2022). Image abbreviations of the article are expanded (Air →
Airplane, Babo → Baboon, Pepp → Peppers, Mon → Monarch, But → Butterfly, Let → Letter, Came →
Cameraman).

Notes on the transcription:

* Two FSIM values are printed without their decimal point (`0981`, Airplane/HBE; `0974`,
  Arial/HBE) and are entered as 0.981 and 0.974.
* Table 6 prints times as minutes′seconds″ or hours̊minutes′seconds″; the `printed` column keeps
  the printed text and `seconds` converts it.
