import numpy as np
from neural_network import Dense, ReLU, MSELoss

# Let's create some dummy data to test the network
# A simple regression problem
X_train = np.random.randn(100, 2)
y_train = X_train[:, 0] + X_train[:, 1] * 2 + np.random.randn(100) * 0.1
y_train = y_train.reshape(-1, 1)

# Build the network
model = [
    Dense(2, 5),    # Input layer with 2 features, leading to 5 neurons
    ReLU(),         # ReLU activation
    Dense(5, 1)     # Output layer with 1 neuron
]

loss_function = MSELoss()

# Training loop
epochs = 1000
learning_rate = 0.01

for i in range(epochs):
    # Forward pass
    output = X_train
    for layer in model:
        output = layer.forward(output)
    
    # Calculate loss
    loss = loss_function.forward(output, y_train)

    # Backward pass
    grad = loss_function.backward(output, y_train)
    for layer in reversed(model):
        grad = layer.backward(grad, learning_rate)

    if (i + 1) % 100 == 0:
        print(f"Epoch {i+1}/{epochs}, Loss: {loss:.4f}")

print("\nTraining complete!")
print(f"Final Loss: {loss:.4f}")

# You can add code here to test the model on new data or save the model.
