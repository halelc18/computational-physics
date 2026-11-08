import numpy as np
import matplotlib.pyplot as plt
from functions import *

def simpson_method(F, N_values: np.array, include_end = True):
    # returns an Array of solutions for different N values
    sums_per_N = []

    for N in N_values:
        # N must be even
        if N < 2 or N % 2 != 0:
            raise ValueError("N must be a positive even number")
        # For this exercise all functions are scale to an interval between 0 and 1, so upper_lim-lower_lim = 1 => h=1/N
        h = 1.0 / N

        total = F(0)
        for i in range(1, N):
            if i % 2 == 0:
                total += 2 * F(h * i)
            else:
                total += 4 * F(h * i)
        if(include_end):
            total += F(1)


        total *= h / 3
        sums_per_N.append(total)

    return np.array(sums_per_N)


if __name__ == '__main__':
    # Very accurate solution of the integral as a baseline for calculating the error
    int_solution = 1.31102878

    # Testing the Simpson Method
    N_ranges = 2**np.arange(1, 21, dtype=np.int64)    
    # sums_per_N = simpson_method(F_optim, N_ranges)
    sums_per_N = simpson_method(F_optim, N_ranges, False)

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2)

    ax1.bar(N_ranges, height=sums_per_N, width=N_ranges/2)
    ax2.bar(N_ranges, height=np.abs(sums_per_N[-1] - sums_per_N), width=N_ranges/2)
    ax1.hlines(sums_per_N[-1], xmin=0, xmax=N_ranges[-1]*2, color="red", label=f"converged value = {sums_per_N[-1]:.3f}")
    ax1.legend()
    ax1.set_xscale('log', base=10)
    ax2.set_xscale('log', base=10)
    ax2.set_yscale('log', base=10)
    print(sums_per_N)

    ax1.set_title("Calculated Value with N points")
    ax2.set_title("Estimated error")

    ax1.grid()
    ax2.grid()

    fig.tight_layout()

    plt.xlabel("N")
    plt.ylabel("F")

    plt.show()