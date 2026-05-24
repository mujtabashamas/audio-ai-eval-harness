from __future__ import annotations

import numpy as np

from audio_eval.metrics import EPS


def test_eps_is_positive() -> None:
    assert EPS > 0


def test_numpy_available() -> None:
    data = np.array([1.0, -1.0], dtype=np.float32)
    assert float(np.max(np.abs(data))) == 1.0
