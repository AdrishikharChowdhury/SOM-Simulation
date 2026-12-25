from dataclasses import dataclass

import numpy as np


@dataclass
class DistanceTestClass:
    test_id: str
    data: np.ndarray
    weight: np.ndarray
    expected: float
