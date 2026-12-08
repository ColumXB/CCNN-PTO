from pto import run, rnd

import numpy as np  # only for data processing, not used in the generator


better = min


def generator(n_inputs, n_layers, n_width, n_outputs):

    network = []
    # input connections
    network.append([[(1, rnd.normalvariate(0, 1)) for _ in range(n_inputs)] for _ in range(n_width)])

    # main connection body (-1 as input connections)
    for _ in range(n_layers - 1):    
        network.append([[(rnd.randint(0,1), rnd.normalvariate(0, 1)) for _ in range(n_width)] for _ in range(n_width)])

    # output connections
    network.append([[(1, rnd.normalvariate(0, 1)) for _ in range(n_width)] for _ in range(n_outputs)])

    return network


def activation_function(x):
    # sigmoid
    return 1 / (1 + np.exp(-x))


def forward_propagate(network, inputs):

    for layer in network:
        outputs = []
        for node in range(len(layer)):
            sum_weight = sum([weight * connection_toggle * input 
                              for (connection_toggle, weight), input 
                              in zip(layer[node], inputs)])
            outputs.append(activation_function(sum_weight))

        inputs = outputs  

    return outputs


def fitness(network):
    # XOR fitness
    inputs = [[0,0],[0,1],[1,0],[1,1]]
    targets = [[0],[1],[1],[0]]
    sum_error = 0
    for input_vector, target_vector in zip(inputs, targets):
        outputs = forward_propagate(network, input_vector)
        sum_error += sum([(target - output) ** 2 for target, output in zip(target_vector, outputs)])
    return sum_error


# Set parameters, run example on PTO, print results
if __name__ == "__main__":
    n_inputs = 2
    n_layers = 5
    n_width = 5
    n_outputs = 1

    (pheno, geno), fx, num_gen = run(
        generator,
        fitness,
        gen_args=(n_inputs, n_layers, n_width, n_outputs),
        fit_args=(),
        better=better,
    )

    print(f"Solution {pheno}")
    print(f"Fitness {fx}")
