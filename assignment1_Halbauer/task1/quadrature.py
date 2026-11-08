import numpy as np
import matplotlib.pyplot as plt
from functions import *
from trapezoid import trapezoid_method
from simpson import *

def P_n(N, x): 
    # recursively calculates the nth legendre polynomial
    if(N == 0):
        return 1
    if(N == 1):
        return x
    
    p = ((2*N - 1) * x * P_n(N-1, x) - (N-1)* P_n(N-2, x))/(N)
    return p


def find_roots(N): 
    # Finds the nth root of a legendre Polynomial using the Newton-Rhapson method
    # Approximate the roots:
    k = np.arange(1, N+1)
    app_roots = np.cos(np.pi * (4*k - 1)/(4 * N + 2))
    # Find roots using newton-rhapson
    roots = np.array([])
    for app in app_roots:
        roots = np.append(roots, newton_rhapson(app, N))
        pass

    return roots

def P_n_abl(N, x):
    # recursively calculates the derivative of the nth legendre polynomial
    if(N == 0):
        return 0
    if(N == 1):
        return 1
    return N * P_n(N-1, x) + x * P_n_abl(N-1, x)

def newton_rhapson(app, N):
    # Finds roots using the newton-rhapson method
    x_t = app

    while(np.abs(P_n(N, x_t)) > 10**(-5)):
        x_t = x_t - (P_n(N, x_t)/P_n_abl(N, x_t))
        pass
    return x_t

def calc_weights(N, roots):
    # Calculates w_i, which are used as weights in the Gauss-Legendre procedure
    w = np.array([])
    for root in roots:
        w_i = 2/((1-root**2) * P_n_abl(N, root)**2)
        w = np.append(w, w_i)
    return w


def calc_integral(F, x_i = find_roots(10), w_i = calc_weights(10, find_roots(10))):
    # Calculates the Integral of F, F has to be a Function defined between 0 and 1 
    sum = 0
    for i in range(0, len(x_i)):
        sum += 1/2 * w_i[i] * F(x_i[i]) # 1/2 is because of the coordinate transformation so the integral limits are from -1 to 1 (only works because F is symmetrical)
        pass
    return sum

def calc_integral_with_a(x_i, w_i, F, a):
    # Calculates the Integral of F, F has to be a Function defined between 0 and 1, "a" is the upper limit of the Integral
    sum = 0
    for i in range(0, len(x_i)):
        sum += 1/2 * w_i[i] * F(x_i[i], a) # 1/2 is because of the coordinate transformation so the integral limits are from -1 to 1 (only works because F is symmetrical)
        pass
    return sum

if(__name__ == "__main__"):
    # Very accurate solution of the integral as a baseline for calculating the error
    int_solution = 1.31102878

    N_ranges_gauss = range(2, 22, 2)
    N_ranges_trap = np.arange(1, 150) * 2

    # Function to integrate (imported from functions.py)
    func = F_optim
    include_end = True # Set True if the last integration point can be added

    # -------------------comparison of the 3 methods-------------------------
    # ---------Gauss-Legendre------------
    sol = np.array([])
    for N in N_ranges_gauss:
        roots = find_roots(N)
        weights = calc_weights(N, roots)

        sol = np.append(sol, calc_integral(func, roots, weights))
        pass
    # -----------------------------------
    
    # trapezoid and simpson
    sol_trap = trapezoid_method(func, N_ranges_trap, include_end)
    sol_simpson = simpson_method(func, N_ranges_trap, include_end)

    # Plots
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2)
    fig2, (ax3) = plt.subplots(nrows=1, ncols=1)

    ax3.plot(N_ranges_trap, np.abs((int_solution- sol_trap)), label="E(N) trapezoid")
    ax3.plot(N_ranges_trap, np.abs((int_solution- sol_simpson)), label="E(N) simpson")
    ax3.plot(N_ranges_gauss, np.abs((int_solution- sol)), label="E(N) Gauss-Legendre")
    ax3.set_yscale("log", base=10)
    ax3.set_xscale("log", base=10)
    ax3.set_ylabel("Error(N)")
    ax3.set_xlabel("N")
    ax3.grid()
    ax3.legend()
    ax3.set_title("comparison of Errors(N) - optimised")
    fig2.tight_layout()

    # -------------------Solution only for Gauss-Legendre-------------------------
    ax1.bar(N_ranges_gauss, height=sol, width=1)
    ax1.hlines(sol[-1], xmin=0, xmax=30, color="red", label=f"converged value = {sol[-1]:.3f}")
    ax2.bar(N_ranges_gauss, height=np.abs(int_solution - sol), width=1)
    ax2.set_yscale("log", base=10)
    ax1.legend()
    ax1.set_title("Calculated Value with N points")
    ax2.set_title("Estimated error")
    ax1.grid()
    ax2.grid()
    fig.tight_layout()
    ax1.set_xlabel("N")
    ax1.set_ylabel(r"$\int F_N(x)$")
    ax2.set_xlabel("N")
    ax2.set_ylabel("Error(N)")
    plt.show()