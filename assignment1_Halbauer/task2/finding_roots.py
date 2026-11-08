import numpy as np
import matplotlib.pyplot as plt

M1 = 1.98e30 # Mass Sun
M2 = 5.97e27 # Mass Earth
R = 1.49e11 # Distance between Sun and Earth
mu = M2/(M1+M2)


def F(x):
    return (x**5 + (mu-3)*(x**4) + (3-2*mu) * (x**3) - mu*(x**2) + 2*mu*x - mu)

def F_abl(x): 
    # Derivative of F(x)
    return (5* (x**4) + 4*(mu-3)*(x**3) + 3*(3-2*mu)*(x**2) - 2*mu*x + 2*mu)


# ---------------Bisection Method---------------------------
n_range = 1000 # Number of section the x-Axis is divided in.

# Since x = r/R, the maximum of x is 1 => We divide this solution by our number of intervals to get the length of an interval
h = 1/n_range # To estimate the region where F(x) becomes 0

a = 0 # lower bound
b = 0 # upper bound

for i in range(0, n_range):
    if(F(i*h) * F((i+1) * h)) < 0: # Checks if the function is crosses y = 0 in each interval
        a = i*h
        b = (i+1) * h
        break
    pass

num_iter = 0
x_0 = (a+b)/2 # initial guess
x_n = np.array([]) # saving the solution for each iteration

# Finding the root using the bisection method
while(np.abs(F(x_0)) > 10**(-12)):
    num_iter = num_iter + 1
    if(F(x_0) == 0): # root found
        break
    if(F(x_0) * F(b)) < 0: # root must be right of x_0
        a = x_0
    else: # root must be left of x_0
        b = x_0
    x_0 = (a+b)/2 # center of the interval
    x_n = np.append(x_n, x_0)
    pass

# Plots the error of the bisection method for each iteration
plt.plot(np.arange(1, num_iter, 1), np.abs(x_n[:-1] - x_n[-1]), label="bisection method")

# -----------------------Newton-Rhapson---------------------

x_t = 0.5 # initial guess for the object being exactly in the middle of sun and earth
x_n = np.array([]) # saving the solution for each iteration
num_iter = 0

while(np.abs(F(x_t)) > 10**(-12)):
    x_t = x_t - (F(x_t)/F_abl(x_t))
    num_iter += 1
    x_n = np.append(x_n, x_t)
    pass

# ----------------------------------------------------------

# Plotting the error of the Newton-Rhapson method for each iteration
plt.plot(np.arange(1, num_iter, 1), np.abs(x_n[:-1] - x_n[-1]), label="Newton-Rhapson")
print(f"Estimated L: {(x_n[-1] * R):.2e}")
n = np.arange(1, num_iter, 1)

# ---------showing that Newton-Rhapson error falls quadratically (with q = 3)----------------
starting_error = np.abs(x_n[0] - x_n[-1])
errors = np.array([starting_error])
q=3

for i in range(0, len(n)-1):
    errors = np.append(errors, q*errors[-1]**2)
    pass
# -------------------------------------------------------------------------------------------

# Plots
plt.plot(n, errors, label=f"quadratically, q={q}")
plt.yscale("log", base=10)
plt.grid()
plt.legend()
plt.xlabel("iteration n")
plt.ylabel(r"$\left|x_n - x\right|$")
plt.title("Errors of root finding algorithms")
plt.show()
