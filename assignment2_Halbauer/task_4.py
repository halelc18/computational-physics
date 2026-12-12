import numpy as np
from task_3_model import *
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
from pathlib import Path

# Used to track the process-time
start = time.perf_counter()
save_dir = Path(r"C:\_TU_GRAZ\comp_physics\project_2\task_4")

# Parameters
N = 3000 # number of training points
alpha = 1
kappa = 1
omega = 1
L = 6

def f_theta(g_theta, c = 1):
    return c * torch.tanh(g_theta)

def Phi_theta(x, f_theta):
    return torch.exp(-alpha * (torch.sum(x**2, dim=1)) + f_theta)

def V(x):
    return (omega**2/2) * (x[:, 0]**2 + x[:, 1]**2) + kappa/2 * (x[:, 0] - x[:, 1])**2

def E_0():
    return 0.5 * (omega + np.sqrt(omega**2 + 2*kappa))

# With sigma=L/3, the probability of sampling points inside -L, L is about 99.7%
def sample_x(N, sigma=L/3):
    x = sigma * torch.randn(N, 2)
    w = torch.exp((x**2).sum(dim=1) / (2 * sigma**2))  # Gewichte 1/q(x), bis auf Konstante
    x.requires_grad_(True)
    return x, w

def E(Phi_pred, x_vals, w):
    # Loss for randomly sampled points, used for training
    grad = torch.autograd.grad(
        outputs=Phi_pred,
        inputs=x_vals,
        grad_outputs=torch.ones_like(Phi_pred),
        create_graph=True,
    )[0]

    e_theta = 0.5 * (grad**2).sum(dim=1) + V(x_vals) * Phi_pred**2
    return (w * e_theta).sum() / (w * Phi_pred**2).sum()

def E_on_grid(model, L, M=400):
    # Loss on a grid of points, used for evaluation and plotting
    x1_axis = torch.linspace(-L, L, M)
    x2_axis = torch.linspace(-L, L, M)

    X1, X2 = torch.meshgrid(x1_axis, x2_axis, indexing="ij")
    x_grid = torch.stack((X1.reshape(-1), X2.reshape(-1)), dim=1)
    x_grid.requires_grad_(True)

    g = model(x_grid).squeeze(-1)
    psi = Phi_theta(x_grid, f_theta(g))

    grad = torch.autograd.grad(
        outputs=psi,
        inputs=x_grid,
        grad_outputs=torch.ones_like(psi),
    )[0]

    e_density = (0.5 * (grad**2).sum(dim=1) + V(x_grid) * psi**2).detach().reshape(M, M)
    psi_sq = (psi**2).detach().reshape(M, M)

    # 2D trapezoid rule: first over x2 (dim=1), then over x1 (dim=0)
    numerator = torch.trapezoid(torch.trapezoid(e_density, x=x2_axis, dim=1), x=x1_axis, dim=0)
    denominator = torch.trapezoid(torch.trapezoid(psi_sq, x=x2_axis, dim=1), x=x1_axis, dim=0)

    return (numerator / denominator).item()


# Parameters for training
# To load a pretrained model, set the layers to one of the saved files.
layers = [2, 32, 32, 1]
activation_func = nn.Tanh
learning_rate = 1e-3
num_epochs = 10000
min_loss = 1e-12 # indicates when the model should stop learning

# Initialising model
model = NeuralNetwork(layers_dim=layers, activation_func=activation_func)
# if a model with the same dimensions already exists and is saved, load:
try:
    loaded_model = torch.load(save_dir / f"Ground_state_{layers}.pt")

    if(loaded_model is not None):
        model.load_state_dict(loaded_model)

        # Parameters can be changed here to continue training the model
        num_epochs = 10000 # Set 0 to not continue training the model
        learning_rate = 1e-4
except FileNotFoundError:
    print("No saved model found. Training a new model.")

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# initializing running variables
epoch = 0
loss = np.inf
sigma = L / 3  # Standardabweichung der Normalverteilung

# Training loop
x_vals, w = sample_x(N, sigma)
while epoch <= num_epochs:
    g_theta = model(x_vals).squeeze(-1)
    loss = E(Phi_theta(x_vals, f_theta(g_theta)), x_vals, w)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if(epoch % (num_epochs // 10) == 0):
        print(f"Epoch {epoch}: Loss = {E_on_grid(model, L, M=1000):.6e}")
    epoch += 1
    x_vals, w = sample_x(N, sigma)

# Tracking the elapsed time
elapsed = time.perf_counter() - start
print(f"Training took {elapsed:.2f} seconds")

# Saving the models parameters, since an accurate evaluation takes a long training time, the model is saved and can be loaded for evaluation
save_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), save_dir / f"Ground_state_{layers}.pt")

# Plots
info = (
    f"Computation time: {elapsed:.1f} s\n"
    f"RMSE: {loss:.2e}\n"
    f"Layers: {layers}\n"
    f"Epochs: {epoch}\n"
    f"Learning rate: {learning_rate}\n")

model.eval()

with torch.no_grad():
    n_line = 1000
    axis = torch.linspace(-L, L, n_line)
    zeros = torch.zeros_like(axis)

    # Line x2 = 0 (x1 varies)
    x_line1 = torch.stack((axis, zeros), dim=1)
    phi1 = Phi_theta(x_line1, f_theta(model(x_line1).squeeze(-1)))

    # Line x1 = 0 (x2 varies)
    x_line2 = torch.stack((zeros, axis), dim=1)
    phi2 = Phi_theta(x_line2, f_theta(model(x_line2).squeeze(-1)))

plt.figure(figsize=(8, 5))
plt.plot(axis.numpy(), phi1.numpy(), label="x2 = 0")
plt.plot(axis.numpy(), phi2.numpy(), "--", label="x1 = 0")

print(f"Numerical ground-state energy: {E_on_grid(model, L, M=1000):.6f}")
print(f"Analytical ground-state energy: {E_0():.6f}")

plt.xlabel("x1 (for x2 = 0)  /  x2 (for x1 = 0)")
plt.ylabel("Phi")
plt.legend()
plt.grid()
plt.show()