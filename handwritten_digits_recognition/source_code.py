
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = np.load(r"D:\intership Files\handwritten_digits_recognition\mnist.npz")

X_train = data["x_train"]
y_train = data["y_train"]

X_test = data["x_test"]
y_test = data["y_test"]


# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

# Reshaping and normalization
X_train = X_train.reshape(-1, 784).astype(np.float32) / 255.0
X_test = X_test.reshape(-1, 784).astype(np.float32) / 255.0


# One-hot encoding
def one_hot(y):
    return np.eye(10, dtype=np.float32)[y]


y_train_encoded = one_hot(y_train)


# ==========================================
# 3. NEURAL NETWORK ARCHITECTURE
# ==========================================

input_size = 784
hidden_size = 128
output_size = 10


# ==========================================
# 4. INITIALIZE WEIGHTS AND BIASES
# ==========================================

np.random.seed(42)

W1 = (
    np.random.randn(input_size, hidden_size)
    * np.sqrt(2 / input_size)
).astype(np.float32)

b1 = np.zeros((1, hidden_size), dtype=np.float32)

W2 = (
    np.random.randn(hidden_size, output_size)
    * np.sqrt(2 / hidden_size)
).astype(np.float32)

b2 = np.zeros((1, output_size), dtype=np.float32)


# ==========================================
# 5. ACTIVATION FUNCTIONS
# ==========================================

def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)

    e = np.exp(z)

    return e / e.sum(axis=1, keepdims=True)


# ==========================================
# 6. FORWARD PROPAGATION
# ==========================================

def forward_propagation(X):

    Z1 = np.dot(X, W1) + b1

    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2

    A2 = softmax(Z2)

    return Z1, A1, Z2, A2


# ==========================================
# 7. CROSS-ENTROPY LOSS
# ==========================================

def cross_entropy(y_true, y_pred):

    y_pred = np.clip(y_pred, 1e-12, 1.0)

    loss = -np.sum(
        y_true * np.log(y_pred),
        axis=1
    )

    return np.mean(loss)


# ==========================================
# 8. BACKPROPAGATION
# ==========================================

def backpropagation(X, y_true, Z1, A1, A2):

    m = X.shape[0]

    # Output layer gradients
    dZ2 = A2 - y_true

    dW2 = np.dot(A1.T, dZ2) / m

    db2 = np.sum(
        dZ2, axis=0, keepdims=True
    ) / m

    # Hidden layer gradients
    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * (Z1 > 0)

    dW1 = np.dot(X.T, dZ1) / m

    db1 = np.sum(
        dZ1, axis=0, keepdims=True
    ) / m

    return dW1, db1, dW2, db2


# ==========================================
# 9. GRADIENT DESCENT
# ==========================================

def update_parameters(dW1, db1, dW2, db2, learning_rate):

    global W1, b1, W2, b2

    W1 = W1 - learning_rate * dW1

    b1 = b1 - learning_rate * db1

    W2 = W2 - learning_rate * dW2

    b2 = b2 - learning_rate * db2


# ==========================================
# 10. ACCURACY FUNCTION
# ==========================================

def accuracy(y_true, y_pred):

    predictions = np.argmax(y_pred, axis=1)

    return np.mean(predictions == y_true) * 100


# ==========================================
# 11. TRAINING THE NEURAL NETWORK
# ==========================================

epochs = 20
learning_rate = 0.1
batch_size = 128

loss_history = []
accuracy_history = []

print("Training started...\n")

for epoch in range(epochs):

    # Shuffle the training dataset
    indices = np.random.permutation(len(X_train))

    # Mini-batch training
    for start in range(0, len(X_train), batch_size):

        batch_indices = indices[start:start + batch_size]

        X_batch = X_train[batch_indices]

        y_batch = y_train_encoded[batch_indices]

        # Forward propagation
        Z1, A1, Z2, A2 = forward_propagation(X_batch)

        # Backpropagation
        dW1, db1, dW2, db2 = backpropagation(
            X_batch, y_batch, Z1, A1, A2
        )

        # Update weights and biases
        update_parameters(
            dW1, db1, dW2, db2, learning_rate
        )

    # Evaluate training performance
    Z1, A1, Z2, A2 = forward_propagation(X_train)

    loss = cross_entropy(y_train_encoded, A2)

    train_accuracy = accuracy(y_train, A2)

    loss_history.append(loss)

    accuracy_history.append(train_accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {loss:.4f} | "
        f"Accuracy: {train_accuracy:.2f}%"
    )

print("\nTraining completed!")


# ==========================================
# 12. MODEL EVALUATION
# ==========================================

Z1, A1, Z2, A2 = forward_propagation(X_test)

test_accuracy = accuracy(y_test, A2)

test_loss = cross_entropy(one_hot(y_test), A2)

predictions = np.argmax(A2, axis=1)

print("\n----- MODEL EVALUATION -----")

print(f"Test Loss: {test_loss:.4f}")

print(f"Test Accuracy: {test_accuracy:.2f}%")


# ==========================================
# 13. VISUALIZE TRAINING LOSS
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    loss_history,
    marker="o"
)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Cross-Entropy Loss")

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# 14. VISUALIZE TRAINING ACCURACY
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    accuracy_history,
    marker="o"
)

plt.title("Training Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# 15. VISUALIZE DIGIT PREDICTIONS
# ==========================================

plt.figure(figsize=(12, 6))

random_indices = np.random.choice(
    len(X_test), 10, replace=False
)

for i, index in enumerate(random_indices):

    plt.subplot(2, 5, i + 1)

    image = X_test[index].reshape(28, 28)

    plt.imshow(image, cmap="gray")

    actual = y_test[index]

    predicted = predictions[index]

    color = "green" if actual == predicted else "red"

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color=color
    )

    plt.axis("off")

plt.tight_layout()

plt.show()


# ==========================================
# 16. SAVE TRAINED MODEL
# ==========================================

np.savez(
    "trained_model.npz",
    W1=W1,
    b1=b1,
    W2=W2,
    b2=b2
)

print("\nModel saved successfully!")
