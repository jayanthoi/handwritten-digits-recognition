# Handwritten Digit Recognition Using Neural Network



## About the Project

This project is based on handwritten digit recognition using a basic neural network built from scratch in Python. The main purpose of this project is to understand how a neural network learns from images and predicts digits from 0 to 9.

Instead of using TensorFlow or PyTorch, I used NumPy to implement the calculations involved in the neural network. Matplotlib is used to display the images, predictions and training graphs.



## Technologies Used

* Python
* NumPy
* Matplotlib
* MNIST dataset



## How the Project Works

1. Load the MNIST dataset containing handwritten digit images.
2. Convert each 28 x 28 image into an array of 784 pixel values.
3. Normalize the pixel values between 0 and 1 and one-hot encode the training labels.
4. Initialize the weights and biases of the neural network.
5. Perform forward propagation using ReLU and Softmax activation functions.
6. Calculate the cross-entropy loss.
7. Use backpropagation to calculate gradients and gradient descent to update the weights and biases.
8. Repeat the training process and evaluate the model using the test dataset.
9. Display the training graphs and predicted digits.



## Neural Network Structure

|Layer|Number of Neurons|Activation Function|
|-|-:|-|
|Input|784|None|
|Hidden|128|ReLU|
|Output|10|Softmax|

The model is configured to train for 20 epochs with a learning rate of 0.1 and a batch size of 128.



## Project Files

```text
handwritten\_digits\_recognition/
    source\_code.py
    mnist.npz
    README.md
    trained\_model.npz  (generated after training and visualization)
```



## How to Run

1. Install Python and the required libraries:

```bash
   python -m pip install numpy matplotlib
   ```

2. Download the [MNIST dataset](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and place it in the project folder.
3. Make sure the dataset path in `source\_code.py` matches its location on your computer.
4. Open a terminal in the project folder and run:

```bash
   python source\_code.py
   ```



## Output

The program displays the training loss and accuracy for each epoch, followed by the test loss and test accuracy. It also displays graphs of the training performance and ten randomly selected test images with their actual and predicted digits. Correct predictions are shown in green and incorrect predictions in red.

The trained weights and biases are saved in `trained\_model.npz` in the working directory after the visualization windows are closed.



## Learning Outcome

This project helped me explore the basic working of neural networks, including data preprocessing, activation functions, forward propagation, loss calculation, backpropagation and gradient descent. It also gave me practical experience with NumPy arrays and matrix multiplication.



## Future Improvements

* Experiment with different learning rates and hidden layer sizes.
* Add an option to predict digits from user-provided images.
* Create a simple interface for drawing and recognizing handwritten digits.

