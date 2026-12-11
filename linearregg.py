
import matplotlib.pyplot as plt

x = [1, 2, 3, 4, 5]
y = [2, 4, 5, 4, 5]

n = len(x)

sx = sum(x)
sy = sum(y)
sx2 = sum(i*i for i in x)
sxy = sum(x[i]*y[i] for i in range(n))

b = (n*sxy - sx*sy) / (n*sx2 - sx*sx)
a = (sy - b*sx) / n

print("a =", a)
print("b =", b)
print("Equation: y =", a, "+", b, "x")

yp = []
for i in x:
    yp.append(a + b*i)

print("Predicted values:", yp)

plt.scatter(x, y)
plt.plot(x, yp, color='red')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression")
plt.show()
