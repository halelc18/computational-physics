import numpy as np

def F(x):
    return 1/np.sqrt(1-x**4)

def F_dash(x):
    return (-1/2) * 1/np.sqrt(1-x**4)**3 * (-4) * x**3

def F_dash_dash(x):
    return 6*x**2 * (1+x**4) / (1-x**4)**(5/2)

def F_optim(x):
    return 1/np.sqrt(1 + (np.square(np.sin(x * (np.pi/2))))) * (np.pi/2)

def F_cosh(x, a=1):
    return a/np.sqrt(np.cosh(a) - np.cosh(x * a))

def F_cosh_optim(x, a=1):
    return (a * np.cos(x * np.pi/2))/np.sqrt(np.cosh(a) - np.cosh(a * np.sin(x * np.pi/2))) * np.pi/2

def F_e(x, a=1):
    return a/np.sqrt(np.exp(np.abs(a)) - np.exp(np.abs(x*a)))

def F_e_optim(x, a=1):
    return a * np.pi/2 * np.cos(x* np.pi/2)/np.sqrt(np.exp(np.abs(a)) - np.exp(np.abs(np.sin(x* np.pi/2)*a)))

def f_cos(x, a=1):
    return a/np.sqrt(-np.cos(a) + np.cos(x*a))

def f_cos_optim(x, a=1):
    return (a * np.pi/2 * np.cos(x * np.pi/2))/np.sqrt(-np.cos(a) + np.cos(np.sin(np.pi/2 * x)*a))


def poly_div(polynomial, x, V_a):
    if(V_a-polynomial.p_n(x) > 0):
        return (1/np.sqrt(V_a-polynomial.p_n(x)))
    return 1