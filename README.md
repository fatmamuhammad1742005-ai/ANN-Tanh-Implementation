# ANN using tanh Activation Function

This project implements a simple feedforward neural network using the tanh activation function.

## Network Architecture

- 3 Input neurons
- 2 Hidden neurons
- 1 Output neuron
- Activation Function: tanh
- Random weights initialized in range [-0.5, 0.5]
- Bias values:
  - Hidden Layer Bias = 0.5
  - Output Layer Bias = 0.7

## Forward Propagation Steps

1. Multiply inputs by weights.
2. Add bias to each layer.
3. Apply tanh activation function.
4. Compute final output.

## How to Run

```bash
python neural_network_tanh.py
