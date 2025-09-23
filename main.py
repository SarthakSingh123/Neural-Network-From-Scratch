# --- 2. MAIN SCRIPT ---
# This part of the code sets up the data, builds the network, and runs the training loop.

# Prepare the Data
def generate_data():
    np.random.seed(0)
    X = np.random.randn(200, 2)
    y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)
    y = y.reshape(-1, 1)
    return X, y

X, y = generate_data()

# Build the Network
model = [
    Dense(2, 4),  # Input layer (2 neurons) to hidden layer (4 neurons)
    ReLU(),       # Activation function
    Dense(4, 1),  # Hidden layer to output layer (1 neuron)
    Sigmoid()     # Output activation for binary classification
]

loss_function = MSELoss()
learning_rate = 0.1
epochs = 5000

loss_history = []

print("Starting training...")

# The Training Loop
for i in range(epochs):
    # Forward pass
    output = X
    for layer in model:
        output = layer.forward(output)
    
    # Calculate Loss
    loss = loss_function.forward(y, output)
    loss_history.append(loss)
    
    # Backward pass
    grad = loss_function.backward(y, output)
    for layer in reversed(model):
        grad = layer.backward(grad, learning_rate)

    if (i + 1) % 500 == 0:
        print(f"Epoch {i+1}/{epochs}, Loss: {loss:.4f}")

print("Training complete!")
print(f"Final Loss: {loss_history[-1]:.4f}")

# Plotting the Results ---
plt.figure(figsize=(10, 6))
plt.plot(loss_history)
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

# Correct order: save the figure first, then show it
plt.savefig('loss_plot.png', dpi=300)
plt.show()
