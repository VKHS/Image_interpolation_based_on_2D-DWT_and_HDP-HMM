# dwt-hdphmm — Python package

Python implementation of *Image interpolation based on 2D-DWT and HDP-HMM*
(Pattern Analysis and Applications 25:361–377, 2022, doi:10.1007/s10044-022-01057-4).

```bash
pip install -e ".[experiments]"          # from this folder; or  pip install -e "python[experiments]"  from the repository root
python -m dwt_hdphmm interpolate ../data/test_images/camera.png camera_x2.png
python -m pytest -q                        # 155 tests, about 3 min
```

```python
from dwt_hdphmm import upscale
upscale("photo.jpg", "photo_x2.png")      # twice the size, grey or colour

from dwt_hdphmm.stochastic import GibbsHMM
print(GibbsHMM().fit(y))                  # a hidden Markov model that finds its number of states
```

```python
from dwt_hdphmm import Model, load_gray, degrade, psnr
model = Model.load("../models/dwt_hdphmm_bicubic_x2_foldA.npz")
hr = load_gray("../data/test_images/camera.png")
print(psnr(hr, model(degrade(hr))))       # 30.71 dB
```

The samplers of `dwt_hdphmm.stochastic` (chapters 16–18) compile a small C kernel on first use and need `cc`,
`gcc` or `clang`; everything else is Python with NumPy, SciPy and Pillow.

The full guide (API, command line, configuration, training, reproducing every table and
figure) is [docs/07_python_guide.md](../docs/07_python_guide.md); the method itself is
described in [docs/02_methodology.md](../docs/02_methodology.md).
