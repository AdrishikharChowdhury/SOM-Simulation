def epoch_show(training_data, weights):
    print("\nTraining Data    Unit Test")
    for training in training_data:
        training.display()
    print("\nNew Weights:\n", weights)