import numpy as np


def get_euclidean_distance(data, weight) -> float:
    return np.sum((weight - data) ** 2)


def weight_updation(weights, learning_rate, data):
    return weights + learning_rate * (data - weights)

def train_epoch(training_data, weights, learning_rate):
    current_bmus = []

    for data in training_data:
        distances = [
            get_euclidean_distance(data.training_input, weight) for weight in weights
        ]

        idx = np.argmin(distances)

        weights[idx] = weight_updation(weights[idx], learning_rate, data.training_input)
        current_bmus.append(idx)

    return current_bmus