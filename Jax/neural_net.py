import jax 
import jax.numpy as jnp
import time

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler

data = load_iris()
X    = data.data
y    = data.target

encoder = OneHotEncoder(sparse_output=False)
y       = encoder.fit_transform(y.reshape(-1, 1))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


def input_params(input_dim, hidden_dim1, hidden_dim2, output_dim, random_key):
    random_keys = jax.random.split(random_key, 3)

    W1 = jax.random.normal(random_keys[0], (input_dim, hidden_dim1))
    b1 = jnp.zeros(hidden_dim1)
    W2 = jax.random.normal(random_keys[1], (hidden_dim1, hidden_dim2))
    b2 = jnp.zeros(hidden_dim2)
    W3 = jax.random.normal(random_keys[2], (hidden_dim2, output_dim))
    b3 = jnp.zeros(output_dim)

    return W1, b1, W2, b2, W3, b3

def forward(params, X):
    W1, b1, W2, b2, W3, b3 = params

    h1 = jax.nn.relu(jnp.dot(X, W1) + b1)
    h2 = jax.nn.relu(jnp.dot(h1, W2) + b2)
    output = jnp.dot(h2, W3) + b3

    return output


def loss(params, X, y, l2_reg=0.001):
    output  = forward(params, X)
    probs   = jax.nn.softmax(output)
    l2_loss = l2_reg * sum([jnp.sum(w**2) for w in params[::2]])
    return -jnp.mean(jnp.sum(y * jnp.log(probs + 1e-8), axis=1)) + l2_loss

def train_step(params, X, y, lr):
    grads = jax.grad(loss)(params, X, y)
    return [(param - lr * grad) for param, grad in zip(params, grads)]

def accuracy(params, X, y):
    preds = jnp.argmax(forward(params, X), axis=1)
    target = jnp.argmax(y, axis=1)
    return jnp.mean(preds == target)

def data_loader(X, y, batch_size):
    for i in range(0, len(X), batch_size):
        yield X[i:i+batch_size], y[i:i+batch_size]


random_key = jax.random.key(int(time.time()))

input_dim = X_train.shape[1]
hidden_dim1 = 64
hidden_dim2 = 8
output_dim  = y_train.shape[1]
lr = 1e-3
batch_size = 32
epochs = 200

params = input_params(input_dim, hidden_dim1, hidden_dim2, output_dim, random_key)

for epoch in range(epochs):
    for X_batch, y_batch in data_loader(X_train, y_train, batch_size):
        params = train_step(params, X_batch, y_batch, lr)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Train Accuracy: {accuracy(params, X_train, y_train)}")
        print(f"Epoch {epoch}, Test Accuracy: {accuracy(params, X_test, y_test)}")

print(f'Final Train Accuracy: {accuracy(params, X_train, y_train)}')
print(f'Final Test Accuracy: {accuracy(params, X_test, y_test)}')