import numpy as np

# Inputs: [Bottom Switch, Top Switch]
# 0 = OFF, 1 = ON
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

# Correct answer: Light
# 0 = OFF, 1 = ON
y = np.array([[0],
              [1],
              [1],
              [0]])

# Random weights, seed 48 = same result every time
rng = np.random.default_rng(48)
W1 = rng.normal(size=(2, 2))  # 2 inputs -> 2 hidden
b1 = np.zeros(2)              # bias for hidden
W2 = rng.normal(size=(2, 1))  # 2 hidden -> 1 output
b2 = np.zeros(1)              # bias for output

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Show prediction BEFORE training
h = sigmoid(X @ W1 + b1)
p = sigmoid(h @ W2 + b2)
print("Before training:", p.round(2).ravel())

# Training: repeat 10000 times
for epoch in range(10000):
    # Forward pass
    h = sigmoid(X @ W1 + b1)   # hidden layer
    p = sigmoid(h @ W2 + b2)   # prediction

    # Error
    d = p - y

    # Backpropagation
    g = (d @ W2.T) * h * (1 - h)

    # Update weights and bias
    W2 -= h.T @ d
    b2 -= d.sum(0)
    W1 -= X.T @ g
    b1 -= g.sum(0)

# Show prediction AFTER training
print("After training: ", p.round(2).ravel())
print("Correct answer: ", y.ravel())

# Save trained weights for app.py
np.savez("weights.npz", W1=W1, b1=b1, W2=W2, b2=b2)
print("Weights saved to weights.npz")