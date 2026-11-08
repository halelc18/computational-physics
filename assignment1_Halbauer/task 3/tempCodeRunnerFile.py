import numpy as np
import matplotlib.pyplot as plt

# Setting the number of coefficients (For Polynomial of Order N-1)
N = 7
n_range = 1e4 * 20 # With this the interval we are checking for is of the size 1e-4
iter_num = 1000 # Number of Polynomials calculated
x_0_array = np.array([[]]) # Saves the roots across all polynomials
dy = 20 / n_range
start = -10

for n in range(0, iter_num):
    print(f"Progress: {n/iter_num}")
    roots_n = np.array([]) # Found roots for this iteration
    coeffs = np.random.uniform(low=0, high=1, size=N) # getting random coefficients

    x = np.arange(-10, 0, dy) # Used for numpy calculations, dy ensures that a the Polynomial is checked in every region of size dy
    # Calculates the Polynomial (way faster than a for)
    F_values = np.sum(
        coeffs * (x[:, np.newaxis]**np.arange(0, len(coeffs))), 
        axis=1
    )
    length = len(F_values)
    # Checks in which intervals the Polynomial has a root
    roots = np.where(F_values[0:length - 1] * F_values[1:length] <= 0, 1, 0)

    for i in range(0, len(roots)): 
        if(roots[i] == 1): # root found
            roots_n = np.append(roots_n, start + i * dy)
    x_0_array = np.append(x_0_array, roots_n)

# Calculating and printing the average root number
avg_roots = len(x_0_array.flatten())/iter_num
print(avg_roots)

# Plots
plt.hist(x_0_array.flatten(), bins=100)
plt.grid()
plt.xlabel("x")
plt.ylabel("num of roots")
plt.title("Finding roots of random polynomials of 6th Order")
plt.tight_layout()
plt.show()