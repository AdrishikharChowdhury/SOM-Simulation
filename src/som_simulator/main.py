import numpy as np

from som_simulator.training import epoch_loop

from .models import TrainingData


def epoch_show(training_data, weights):
    print("\nTraining Data    Unit Test")
    for training in training_data:
        training.display()
    print("\nNew Weights:\n", weights)


def main() -> None:
    rng = np.random.default_rng()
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

    weights, epoch_count, converged = epoch_loop(training_data, weights, learning_rate)

    epoch_show(training_data, weights)

    if converged:
        print(f"\nFeature map converged and took {epoch_count} epochs")


if __name__ == "__main__":
    main()
