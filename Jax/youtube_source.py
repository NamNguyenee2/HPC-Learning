# Source: https://www.youtube.com/watch?v=wq-UsiOkBRU&t=5s

# J - Just in time
# A - Automatic Differentiation
# X - XLA Accelerated liner algebra


# JAX as NumPy
import jax
import jax.numpy as jnp
import numpy as np

a = jnp.array([1, 2, 3])
b = jnp.array([4, 5, 6])

# print(a + b)
# print(jnp.sqrt(a))
# print(jnp.mean(a))
# print(a.reshape(-1, 1))

# import numpy as np
# a = np.array([1, 2, 3])
# a[1] = 10           # jax is immutable

# JIT Compliation
import time

# @jax.jit
# def myfunction(x):
#     return jnp.where(x % 2 == 0, x / 2, 3 * x + 1)

# arr = jnp.arange(100)

# _ = myfunction(arr)         # Warm up

# start = time.perf_counter()
# myfunction(arr).block_until_ready()
# end = time.perf_counter()

# print('time', end - start)

# print(jax.make_jaxpr(myfunction)(arr))

# @jax.jit
# def f(x):
#     if x % 2 == 0:
#         return 1
#     else: 
#         return 0

# f(10)

# Automatic Differentiation

def square(x):
    return x ** 2

# value = 


# def f(x, y, z):
#     return x ** 2 + 2 * y ** 2 + 3 * z ** 2

# x, y, z = 2.0, 3.0, 4.0 

# f = x^2 + 2y^2 + 3z^2
# df/dx = 2x
# df/dy = 4y
# df/dz = 6z

# print('f:', f(x, y, z))
# print('df/dx:', jax.grad(f, argnums=0)(x, y, z))
# print('df/dy:', jax.grad(f, argnums=1)(x, y, z))
# print('df/dz:', jax.grad(f, argnums=2)(x, y, z))
# # print('df/dt:', jax.grad(f, argnums=3)(x, y, z)) # there is no argyment 3

# # df2/dx2 = 2
# print('df2/dx2:', jax.grad(jax.grad(f, argnums=0), argnums=0)(x, y, z)) 
# print('df2/dy2:', jax.grad(jax.grad(f, argnums=1), argnums=1)(x, y, z)) 
# print('df2/dz2:', jax.grad(jax.grad(f, argnums=2), argnums=2)(x, y, z)) 


# def f(arr):
#     return arr[0] ** 2 + 2 * arr[1] ** 2 + 3 * arr[2] ** 2

# print('f:', f([x, y, z]))
# print('df/dx:', jax.grad(f)([x, y, z]))



# #---- Automatic Vectoriztion

# key = jax.random.key(42)

# W = jax.random.normal(key, shape=(150, 100)) # 100 values per input sample, 150 neurons in the next layer
# X = jax.random.normal(key, shape=(10, 100)) # 50 input features per sample, 100 samples

# def calculate_output(x):
#     return jnp.dot(W, x)

# def batched_calculation_loop(X):
#     return jnp.stack([calculate_output(x) for x in X])

# def batched_calculation_manual(X):
#     return jnp.dot(X, W.T)

# batched_calculation_vmap = jax.vmap(calculate_output)

# start = time.perf_counter()
# batched_calculation_loop(X)
# end = time.perf_counter()
# print('time for batched_calculation_loop:', end - start)

# start = time.perf_counter()
# batched_calculation_loop(X)
# end = time.perf_counter()
# print('time for batched_calculation_loop second:', end - start)

# start = time.perf_counter()
# batched_calculation_loop(X)
# end = time.perf_counter()
# print('time for batched_calculation_loop third:', end - start)

# start = time.perf_counter()
# batched_calculation_manual(X)
# end = time.perf_counter()
# print('time for batched_calculation_manual:', end - start)

# start = time.perf_counter()
# batched_calculation_vmap(X)
# end = time.perf_counter()
# print('time for batched_calculation_vmap:', end - start)

# start = time.perf_counter()
# batched_calculation_vmap(X)
# end = time.perf_counter()
# print('time for batched_calculation_vmap second:', end - start)


# print(np.testing.assert_allclose(batched_calculation_loop(X), batched_calculation_manual(X), atol=1E-4, rtol=1E-4))
# print(np.testing.assert_allclose(batched_calculation_loop(X), batched_calculation_vmap(X), atol=1E-4, rtol=1E-4))


# Randomness
key = jax.random.key(42)

keys = jax.random.split(key, 5)

print('key:', key)
print('keys:', keys)