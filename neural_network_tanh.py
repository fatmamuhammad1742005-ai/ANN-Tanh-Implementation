import numpy as np
inputs = np.array([0.2, 0.4, 0.6])

weights_input_hidden = np.random.uniform(-0.5, 0.5, (3, 2))
weights_hidden_output = np.random.uniform(-0.5, 0.5, (2, 1))

bias_hidden = 0.5
bias_output = 0.7

def tanh_activation(x):
    return np.tanh(x)


hidden_input = np.dot(inputs, weights_input_hidden) + bias_hidden
hidden_output = tanh_activation(hidden_input)

final_input = np.dot(hidden_output, weights_hidden_output) + bias_output
final_output = tanh_activation(final_input)

print("Hidden Layer Values:")
print(hidden_output)

print("\nFinal Network Output:")
print(final_output)
