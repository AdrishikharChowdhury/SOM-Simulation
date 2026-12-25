import numpy as np

from som_simulator.core import get_euclidean_distance


def test_get_euclidean_distance():
    data = np.array([1, 2, 3])
    weight = np.array([4, 5, 6])

    result = get_euclidean_distance(data, weight)

    assert result == 27
