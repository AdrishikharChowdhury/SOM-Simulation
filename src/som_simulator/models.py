from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingData:
    training_input: np.ndarray
    unit_test: int = -1

    def display(self):
        print(
            self.training_input, "\t", "N/A" if self.unit_test == -1 else self.unit_test
        )
