import numpy as np
import matplotlib.pyplot as plt
from functions import *
from calc_T import *
from logistic import Logistic
from functools import partial
# This code tries maximising given parameters using gradient descent (or ascent)
N = 20 # Precision for calculating the integral

roots = find_roots(N)
weights = calc_weights(N, roots)


def I(V, v_a, low_lim, up_lim):
    # calculates the Integral using Gauss-Legendre
    sum = 0
    for i in range(0, len(roots)):
        sum += (up_lim - low_lim)/2 * (1/np.sqrt((v_a - V(x=(up_lim - low_lim)/2 * roots[i] + (up_lim + low_lim)/2))))
        pass
    return sum

def dF_da(logistic, h=0.0001):
    # Calculates the partial derivative by a of the functional F using central difference
    a = logistic.a

    F_plus = partial(logistic.F_a, a=a+h)
    F_minus = partial(logistic.F_a, a=a-h)

    return (
        (I(F_plus, 1, 0, 1) / I(F_plus, F_plus(x=1/2), 0, 1/2))
        -
        (I(F_minus, 1, 0, 1) / I(F_minus, F_minus(x=1/2), 0, 1/2))
    ) / (2*h)


def dF_dk(logistic, h=0.0001):
    # Calculates the partial derivative by k of the functional F using central difference
    k = logistic.k

    F_plus = partial(logistic.F_k, k=k+h)
    F_minus = partial(logistic.F_k, k=k-h)

    return (
        (I(F_plus, 1, 0, 1) / I(F_plus, F_plus(x=1/2), 0, 1/2))
        -
        (I(F_minus, 1, 0, 1) / I(F_minus, F_minus(x=1/2), 0, 1/2))
    ) / (2*h)


def gradient_descent():
    # Iteratively finds the maximising parameters a and k
    step_size = 0.01 # Found to be a good starting value
    logistic = Logistic(a=-1/2, k=1) # Ansatz for V(x)
    I_prev = I(logistic.F, 1, 0, 1) + 1 # initialising, value is arbitrary

    # stopping if the difference of the integral of last iteration and of this iteration is small enough or the step size gets small enough
    while(np.abs(I_prev - I(logistic.F, 1, 0, 1)) > 1e-5 and step_size > 1e-5):
        step_size = step_size * 0.99952 # Found to be a good decaying factor without the integral overflowing storage
        I_prev = I(logistic.F, 1, 0, 1)
        print(I_prev) # to look at the progress

        new_a = logistic.a + step_size * dF_da(logistic) # TODO: Implement gradient
        new_k = logistic.k + step_size * dF_dk(logistic)
        logistic.set_a(new_a)
        logistic.set_k(new_k)
        pass
    logistic.fix_boundry_conditions() # Those only have to be fixed after finding the optimal a and k, because maximising T(a)/T(a/2) is independent of these two parameters
    
    # Plots
    x = np.linspace(0, 1, 100)
    y = np.array([])
    for i in x:
        y = np.append(y, logistic.F(i))
    plt.plot(x, y)
    plt.grid()
    plt.xlabel("x")
    plt.ylabel("V(x)")
    plt.title(r"Maximising $\frac{T(a)}{T(a/2)}$")
    plt.show()
    pass

if __name__ == '__main__':
    gradient_descent()



