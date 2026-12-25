import ast
import csv

import numpy as np
import pytest

from som_simulator.core import get_euclidean_distance

FILE_PATH = "tests/test_data"


def load_distance_cases():
    with open(f"{FILE_PATH}/distance_cases.csv", "r", encoding="utf-8") as file:
        distance_cases = csv.DictReader(file)
        return [
            (
                case["test_id"],
                np.array(ast.literal_eval(case["data"])),
                np.array(ast.literal_eval(case["weight"])),
                float(case["expected"]),
            )
            for case in distance_cases
        ]


@pytest.mark.parametrize(
    "test_id, data, weight, expected",
    load_distance_cases(),
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_get_euclidean_distance(test_id, data, weight, expected):
    result = get_euclidean_distance(data, weight)

    assert result == expected, f"Failed test case: {test_id}"
