import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))


@pytest.fixture
def rand_image():
    rng = np.random.default_rng(0)
    return rng.random((32, 48)) * 255.0


@pytest.fixture
def smooth_image():
    y, x = np.mgrid[0:64, 0:64]
    return 128 + 60 * np.sin(x / 7.0) * np.cos(y / 9.0) + 30 * (x > 32)
