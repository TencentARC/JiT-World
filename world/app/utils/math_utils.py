"""Small deterministic mathematical helpers."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def normalize(vector: FloatArray) -> FloatArray:
    """Return a unit vector and reject degenerate input."""
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError("cannot normalize a zero-length vector")
    return vector / length
