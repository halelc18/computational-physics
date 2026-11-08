import numpy as np

# This is the used Ansatz for maximising T(a)/T(a/2)
class Logistic:
    
    def __init__(self, k, a, b = 1, d = 0):
        self.k = k
        self.a = a
        self.b = b
        self.d = d
        pass

    def F(self, x):
        return self.b/(1+np.exp(-self.k * (x + self.a))) + self.d

    def F_a(self, x, a):
        return self.b/(1+np.exp(-self.k * (x + a))) + self.d

    def F_k(self, x, k):
        return self.b/(1+np.exp(-k * (x + self.a))) + self.d

    def set_a(self, a):
        self.a = a

    def set_k(self, k):
        self.k = k

    def fix_boundry_conditions(self):
        # This method ensures that F(0) = 0 and F(1) = 1, so the boundary conditions of the Problem are met.
        self.b = 1 / (
            1 / (1 + np.exp(-self.k * (1 + self.a)))
            - 1 / (1 + np.exp(-self.k * self.a))
        )
        self.d = -self.b / (1 + np.exp(-self.k * self.a))
        pass

        
    pass