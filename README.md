# Neural Network from Scratch

This project is a personal implementation of a simple neural network using only NumPy. The goal is to demonstrate a fundamental understanding of core deep learning concepts by building a model without relying on high-level frameworks like TensorFlow or PyTorch.

### Core Concepts Demonstrated

This project showcases an in-depth understanding of the following key AI/ML concepts:

* **Forward Propagation**: The process of passing input data through the network's layers to produce an output.
* **Backward Propagation**: The core of training, where gradients are calculated to adjust the model's weights and biases.
* **Gradient Descent**: The optimization algorithm used to minimize the model's loss.
* **Activation Functions**: Implementation of common non-linear functions like ReLU and Sigmoid.
* **Loss Functions**: Calculation of the error between the model's predictions and the actual data using Mean Squared Error (MSE).

### Project Structure
.
├── neural_network.py        # Core classes for the neural network
├── main.py                  # Main script to train and test the model
├── README.md                # Project documentation
└── requirements.txt         # List of project dependencies

### Getting Started

To run this project, you need to have Python and NumPy installed.

1.  Clone this repository to your local machine.
2.  Install dependencies: `pip install -r requirements.txt`
3.  Run the main training script: `python main.py`

### Results & Performance
The training process successfully demonstrates that the model is learning. As shown in the graph below, the loss consistently decreased over 5,000 epochs, indicating that the network's predictions are becoming more accurate.

The training finished with a final loss of 0.0401, which shows a high degree of accuracy for this classification problem.
<img width="3000" height="1800" alt="loss_plot" src="https://github.com/user-attachments/assets/81aed302-3f24-4144-a2f5-567974a995c8" />


