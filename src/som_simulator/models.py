class TrainingData:
    def __init__(self, training_input, unit_test) -> None:
        self.training_input = training_input
        self.unit_test = unit_test

    def display(self):
        print(
            self.training_input, "\t", "N/A" if self.unit_test == -1 else self.unit_test
        )