import numpy as np
import matplotlib.pyplot as plt
from functions import *

def trapezoid_method(F, N_values, include_end = True):
    # returns an Array of solutions for different N values
    sums_per_N = np.array([])
    sum = 0

    for N in N_values:
        dy = 1/N
        sum = 0
        for i in range(0, N-1):
            f_i = F(dy * i)
            f_i_next = F(dy * (i + 1))
            sum += dy/2 * (f_i + f_i_next)
            pass
        if(include_end):
            sum += dy/2 * (F(dy * (N-1)) + F(dy * N))
        sums_per_N = np.append(sums_per_N, sum)
        pass
    return sums_per_N

if __name__ == '__main__':
    int_solution = 1.31102878 # Very accurate solution of the integral as a baseline for calculating the error

    N_ranges = 2**np.arange(1, 16, dtype=np.int64)    
    sol = trapezoid_method(F_optim, N_ranges)

    # Plots
    x = np.linspace(0, N_ranges[-1], 10000)
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2)

    ax1.bar(N_ranges, height=sol, width=N_ranges/2)
    ax2.bar(N_ranges, height=np.abs(int_solution - sol), width=N_ranges/2)
    ax1.set_xscale('log', base=10)
    ax2.set_xscale('log', base=10)
    ax2.set_yscale('log', base=10)

    ax1.hlines(sol[-1], xmin=0, xmax=N_ranges[-1]*2, color="red", label=f"converged value = {sol[-1]:.3f}")
    ax1.legend()

    ax1.set_title("Calculated Value with N points")
    ax2.set_title("Estimated error")
    ax1.grid()
    ax2.grid()

    fig.tight_layout()

    plt.xlabel("N")
    plt.ylabel("F")

    plt.show()