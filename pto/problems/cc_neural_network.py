from pto import run, rnd

import numpy as np  # only for data processing, not used in the generator


better = min


def generator(n_inputs, n_layers, n_width, n_outputs):

    network = []
    # input connections
    network.append([[rnd.randint(0, 1) for _ in range(n_inputs)] for _ in range(n_width)])

    # main connection body (-1 as input connections)
    for _ in range(n_layers - 1):    
        network.append([[rnd.randint(0,1) for _ in range(n_width)] for _ in range(n_width)])

    # output connections
    network.append([[rnd.randint(0, 1) for _ in range(n_width)] for _ in range(n_outputs)])

    return network


def activation_function(x):
    # sigmoid
    return 1 / (1 + np.exp(-x))


def forward_propagate(network, inputs, set_weight):

    for layer in network:
        outputs = []
        for node in range(len(layer)):
            sum_weight = sum([set_weight * connection_toggle * input for connection_toggle, input in zip(layer[node], inputs)])
            outputs.append(activation_function(sum_weight))

        inputs = outputs  

    return outputs


def fitness(network, set_weight):
    # XOR fitness
    inputs = [[0,0],[0,1],[1,0],[1,1]]
    targets = [[0],[1],[1],[0]]
    sum_error = 0
    for input_vector, target_vector in zip(inputs, targets):
        outputs = forward_propagate(network, input_vector, set_weight)
        sum_error += sum([(target - output) ** 2 for target, output in zip(target_vector, outputs)])
    return sum_error


# Set parameters, run example on PTO, print results
if __name__ == "__main__":
    n_inputs = 2
    n_layers = 5
    n_width = 5
    n_outputs = 1

    set_weight = [1.0]

    (pheno, geno), fx, num_gen = run(
        generator,
        fitness,
        Solver="random_search",
        gen_args=(n_inputs, n_layers, n_width, n_outputs),
        fit_args=(set_weight),
        better=better,
    )

    print(f"Solution {pheno}")
    print(f"Fitness {fx}")

