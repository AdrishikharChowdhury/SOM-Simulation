# SOM Simulator

A small interactive command-line simulator for a basic Self-Organizing Map (SOM) training process.

This project generates random binary input vectors and random weight vectors, then trains the weights by repeatedly selecting the best-matching unit (BMU) for each input and updating it. After each epoch, it prints the current input-to-unit assignments and the updated weights.

## Features

- Interactive CLI prompts for training setup
- Random generation of binary training vectors
- Random initialization of weight vectors
- BMU selection using squared Euclidean distance
- Weight update for the winning unit
- Per-epoch display of assignments and weights
- Convergence check based on stable BMUs and stable weights
- Maximum epoch limit to prevent infinite loops

## Requirements

- Python `>=3.14` (as configured in `pyproject.toml`)
- [NumPy](https://numpy.org/)
- [uv](https://docs.astral.sh/uv/) (recommended for running/managing the project)

## Installation

Clone the repository and install dependencies with `uv`:

```bash
git clone <repository-url>
cd SOM-simulator
uv sync
```

## Usage

Run the simulator with:

```bash
uv run som-simulator
```

You will be prompted for:

- the number of input vectors to generate
- the size (dimension) of each vector
- the number of weight vectors to initialize

Example session:

```text
Enter the number of vectors you want to input: 4
Enter the size of the each training data: 3
Enter the number of weight vectors you want to input: 2

Epoch: 1

Training Data    Unit Test
[1 0 1] 	 0
[0 1 0] 	 1
[1 1 0] 	 0
[0 0 1] 	 1

New Weights:
 [[...]
  [...]]

Feature map converged and took 2 epochs
```

The exact values will vary because the training data, initial weights, and learning rate are generated randomly.

## How it works

For each epoch, the simulator:

1. Computes the squared Euclidean distance between each input vector and each weight vector.
2. Selects the index of the closest weight vector as the BMU.
3. Updates the winning weight vector using:

   ```text
   new_weight = old_weight + learning_rate * (input - old_weight)
   ```

4. Records the BMU assignment for each input.
5. Prints the current epoch state.

Training stops when either:

- the BMU assignments are unchanged from the previous epoch and the weights are effectively unchanged (`atol=1e-5`), or
- the maximum epoch limit (`100`) is reached.

## Project structure

```text
.
├── pyproject.toml
├── README.md
└── src/
    └── som_simulator/
        ├── __init__.py      # Package entry export
        ├── main.py          # CLI entry point
        ├── models.py        # TrainingData data model
        ├── core.py          # Distance and weight update logic
        ├── training.py      # Epoch loop and convergence check
        ├── display.py       # Console output helpers
        └── constants.py     # Training constants
```

## Notes

- This is a simple educational simulator, not a full-featured SOM framework.
- Training inputs are currently generated as random binary vectors (`0` or `1`).
- The learning rate is randomly chosen at startup.
- Output is text-based and printed to the terminal.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
