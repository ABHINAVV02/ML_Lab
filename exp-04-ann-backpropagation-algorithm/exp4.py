import numpy as np
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [0], [0], [1]])
weights = np.random.rand(2, 1)
bias = np.random.rand(1)
learning_rate = 0.1
for epoch in range(10000):
    z = np.dot(X, weights) + bias
    y_pred = sigmoid(z)
    error = y - y_pred
    gradient = y_pred * (1 - y_pred)
    weights += learning_rate * np.dot(X.T, error * gradient)
    bias += learning_rate * np.sum(error * gradient)
res = "AND Gate Output:\n"
for i in X:
    output = sigmoid(np.dot(i, weights) + bias)
    res += f"{i} -> {round(output[0])}\n"
print(res)

# to write result to external file
with open("MLLab\exp-04-ann-backpropagation-algorithm-ABHINAVV02\output.txt", "w") as f:
    f.write(res)
