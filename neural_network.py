# A good practice is to implement each component as a class

import numpy as np

# A simple class to represent a fully connected layer
class Dense:
    def __init__(self, input_dim, output_dim):
        # Initialize weights and biases
        self.weights = np.random.randn(input_dim, output_dim) * 0.01
        self.biases = np.zeros(output_dim)

    def forward(self, input):
        # Implement the forward pass: a simple matrix multiplication
        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output, learning_rate):
        # Implement the backward pass to calculate gradients and update weights
        grad_weights = np.dot(self.input.T, grad_output)
        grad_input = np.dot(grad_output, self.weights.T)
        self.weights -= learning_rate * grad_weights
        self.biases -= learning_rate * grad_output.sum(axis=0)
        return grad_input

# A class for the ReLU activation function
class ReLU:
    def forward(self, input):
        return np.maximum(0, input)

    def backward(self, grad_output):
        return grad_output * (self.forward(self.input) > 0)

# A class for the Mean Squared Error (MSE) loss function
class MSELoss:
    def forward(self, predictions, targets):
        return np.mean((predictions - targets)**2)

    def backward(self, predictions, targets):
        return 2 * (predictions - targets) / len(predictions)

# You can add more classes for other layers (e.g., Sigmoid) and losses as you build the project.
