import numpy as np

from .constants import (
    epoch_count,
    max_epochs,
    previous_bmus,
    previous_weights,
    rng,
)


class TrainingData:
    def __init__(self, training_input, unit_test) -> None:
        self.training_input = training_input
        self.unit_test = unit_test

    def display(self):
        print(
            self.training_input, "\t", "N/A" if self.unit_test == -1 else self.unit_test
        )


def get_euclidean_distance(data, weight) -> float:
    edistance = 0.0
    for i in range(len(data)):
        edistance += (weight[i] - data[i]) ** 2

    return edistance


def weight_updation(weights, learning_rate, data):
    new_weights = np.empty_like(weights)
    new_weight = 0.0
    for idx, weight in enumerate(weights):
        new_weight = weight + learning_rate * (data[idx] - weight)
        new_weights[idx] = new_weight
    return new_weights


def epoch_show(training_data, weights):
    print("\nTraining Data    Unit Test")
    for training in training_data:
        training.display()
    print("\nNew Weights:\n", weights)


def epoch(training_data, weights, learning_rate):
    current_bmus = []

    for data in training_data:
        distances = [
            get_euclidean_distance(data.training_input, weight) for weight in weights
        ]

        idx = np.argmin(distances)

        weights[idx] = weight_updation(weights[idx], learning_rate, data.training_input)
        current_bmus.append(idx)

    return current_bmus


def main() -> None:
    global epoch_count,previous_bmus,previous_weights,rng
    
    number_of_data = int(input("Enter the number of vectors you want to input: "))
    size_of_data = int(input("Enter the size of the each training data: "))
    training_data = np.empty(number_of_data, dtype=object)
    learning_rate = rng.uniform(0, 1)
    number_of_weights = int(
        input("Enter the number of weight vectors you want to input: ")
    )

    # Training Set Object Making
    for i in range(number_of_data):
        training_input = TrainingData(rng.integers(0, 2, size=size_of_data), -1)
        training_data[i] = training_input
    weights = rng.uniform(0, 1, size=(number_of_weights, size_of_data))

    epoch_show(training_data, weights)

    # Euclidean Distance Calculation
    while epoch_count < max_epochs:
        epoch_count += 1

        current_bmus = epoch(training_data, weights, learning_rate)

        print(f"\nEpoch: {epoch_count}")

        for data, bmu in zip(training_data, current_bmus):
            data.unit_test = bmu

        epoch_show(training_data, weights)

        if (
            previous_bmus is not None
            and previous_weights is not None
            and previous_bmus == current_bmus
            and np.allclose(previous_weights, weights, atol=1e-5, rtol=0)
        ):
            print("\nFeature map converged!")
            break

        previous_bmus = current_bmus.copy()
        previous_weights = weights.copy()
    else:
        print("\nMaximum epoch limit reached.")


if __name__ == "__main__":
    main()
