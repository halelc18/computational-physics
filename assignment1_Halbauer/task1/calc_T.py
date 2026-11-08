import numpy as np
import matplotlib.pyplot as plt
from quadrature import *

def int_T(a_max):
    N = 16 # Precision for calculating the integral

    a_range = np.linspace(0, a_max, 100)
    sol = np.array([])
    # calculating roots and weights for the Gauss-Legendre quadrature 
    roots = find_roots(N)
    weights = calc_weights(N, roots)

    for a in a_range:
        # sol = np.append(sol, calc_integral_with_a(roots, weights, F_cosh_optim, a))
        # sol = np.append(sol, calc_integral_with_a(roots, weights, F_e_optim, a))
        sol = np.append(sol, calc_integral_with_a(roots, weights, f_cos_optim, a))
        pass
    return sol, a_range

if __name__ == '__main__':
    sol, a_range = int_T(np.pi)

    plt.plot(a_range, sol)
    # plt.title(r"$V(x) = e^{\left|x\right|}$")
    plt.title(r"$V(x) = -cos(x)$")

    plt.xlabel("a")
    plt.ylabel("T(a)")
    plt.grid()
    plt.tight_layout()
    plt.show()