import numpy as np

from som_simulator.constants import MAX_EPOCHS
from som_simulator.core import train_epoch
from som_simulator.display import epoch_show


def epoch_loop(training_data, weights, learning_rate):
    epoch_count = 0
    previous_bmus = None
    previous_weights = None
    converged = False

    while epoch_count < MAX_EPOCHS:
        epoch_count += 1

        current_bmus = train_epoch(training_data, weights, learning_rate)

        print(f"\nEpoch: {epoch_count}")

        for data, bmu in zip(training_data, current_bmus):
            data.unit_test = bmu

        epoch_show(training_data, weights)

        # Check convergence against the previous epoch
        if (
            previous_bmus is not None
            and previous_weights is not None
            and previous_bmus == current_bmus
            and np.allclose(previous_weights, weights, atol=1e-5, rtol=0)
        ):
            converged = True
            break

        # Store snapshots for the next convergence check
        previous_bmus = current_bmus.copy()
        previous_weights = weights.copy()

    if not converged:
        print("\nMaximum epoch limit reached.")

    return weights, epoch_count, converged
