import ast
import csv

import numpy as np
import pytest

from som_simulator.core import get_euclidean_distance

from .test_data.models import DistanceTestClass

FILE_PATH = "tests/test_data"


def load_distance_cases():
    with open(f"{FILE_PATH}/distance_cases.csv", "r", encoding="utf-8") as file:
        distance_cases = csv.DictReader(file)
        return [
            DistanceTestClass(
                test_id=case["test_id"],
                data=np.array(ast.literal_eval(case["data"])),
                weight=np.array(ast.literal_eval(case["weight"])),
                expected=float(case["expected"]),
            )
            for case in distance_cases
        ]


@pytest.mark.parametrize(
    "case",
    load_distance_cases(),
    ids=lambda case: case.test_id,
)
def test_get_euclidean_distance(case):
    result = get_euclidean_distance(case.data, case.weight)

    assert result == case.expected, f"Failed test case: {case.test_id}"
