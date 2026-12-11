
import numpy as np

data = np.array([
    [35,8.4,8.0,1.0], [10,2.0,6.5,8.5],
    [9,3.5,6.2,6.5], [30,10.4,5.0,1.5],
    [20,6.5,6.5,7.5], [23,6.2,7.3,4.5],
    [28,12.4,6.4,4.0], [8,7.0,6.0,10.0],
    [29,5.8,6.1,3.0], [4,3.0,5.4,11.0],
    [18,6.0,7.3,4.5], [14,5.5,6.6,5.5],
    [32,9.0,6.5,2.5], [6,1.1,5.8,7.0],
    [8,2.1,7.1,9.0], [37,10.0,8.5,2.0],
    [25,7.0,5.5,3.0], [15,5.0,5.0,4.5],
    [30,9.3,7.9,3.0], [10,4.4,4.5,7.9]
])

y = data[:, 0]
x = data[:, 1:]

x = np.column_stack((np.ones(len(y)), x))

b = np.linalg.inv(x.T @ x) @ x.T @ y

pred = x @ b

print("Intercept:", b[0])
print("B1:", b[1])
print("B2:", b[2])
print("B3:", b[3])

print("\nRegression Equation:")
print("Y =", b[0], "+", b[1], "X1 +", b[2], "X2 +", b[3], "X3")

print("\nActual and Predicted Values:")
for i in range(len(y)):
    print(y[i], pred[i])
