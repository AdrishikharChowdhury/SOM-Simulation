import numpy as np


class TrainingData:
    def __init__(self, training_input, unit_test) -> None:
        self.training_input = training_input
        self.unit_test = unit_test

    def display(self):
        print(
            self.training_input, "\t", "N/A" if self.unit_test == -1 else self.unit_test
        )


def main() -> None:
    rng = np.random.default_rng(seed=1)
    number_of_data = int(input("Enter the number of vectors you want to input: "))
    size_of_data = int(input("Enter the size of the each training data: "))
    training_data = np.empty(number_of_data, dtype=object)

    for i in range(number_of_data):
        training_input = TrainingData(rng.integers(0, 2, size=size_of_data), -1)
        training_data[i] = training_input

    weights = rng.uniform(0, 1, size=(2, 3))

    print("\nTraining Data    Unit Test")
    for training in training_data:
        training.display()

    print("\nWeights:\n", weights)


if __name__ == "__main__":
    main()
