import numpy as np
import matplotlib.pyplot as plt

# --- 1. CORE NEURAL NETWORK CLASSES ---
# These are the building blocks from the original neural_network.py file.

# Base class for all layers
class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        # Must be implemented by subclasses
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        # Must be implemented by subclasses
        raise NotImplementedError

# A class for a fully connected layer
class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.biases = np.zeros((1, output_size))

    def forward(self, input_data):
        self.input = input_data
        return np.dot(self.input, self.weights) + self.biases

    def backward(self, output_gradient, learning_rate):
        weights_gradient = np.dot(self.input.T, output_gradient)
        biases_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        self.weights -= learning_rate * weights_gradient
        self.biases -= learning_rate * biases_gradient
        return input_gradient

# A class for the ReLU activation function
class ReLU(Layer):
    def forward(self, input_data):
        self.input = input_data
        return np.maximum(0, input_data)

    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.input > 0)

# A class for the Sigmoid activation function
class Sigmoid(Layer):
    def forward(self, input_data):
        self.output = 1 / (1 + np.exp(-input_data))
        return self.output

    def backward(self, output_gradient, learning_rate):
        return self.output * (1 - self.output) * output_gradient

# A class for Mean Squared Error (MSE) Loss
class MSELoss:
    def forward(self, y_true, y_pred):
        return np.mean(np.power(y_true - y_pred, 2))

    def backward(self, y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size
