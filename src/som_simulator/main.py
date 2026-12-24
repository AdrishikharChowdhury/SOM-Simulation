import numpy as np


def main() -> None:
    rng=np.random.default_rng(seed=1)
    
    training_input=rng.integers(0,2,size=(5,3))
    weights = rng.uniform(0,1,size=(2,3))

    print(weights)
    print(training_input)


if __name__ == "__main__":
    main()
