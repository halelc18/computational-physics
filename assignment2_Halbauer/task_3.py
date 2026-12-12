import numpy as np
from task_3_model import *
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
from pathlib import Path

# Used to track the process-time
start = time.perf_counter()
save_dir = Path(r"C:\_TU_GRAZ\comp_physics\project_2")

# Parameters
D = 1
sigma = 0.5
L = 4
N = 60
T = 1

def sample_x(N):
    # generates N random points in the domain [-L, L]^3 x [0, T]
    x = torch.empty(N, 4)
    x[:, :3] = (2*torch.rand(N, 3) - 1) * L   
    x[:, 3] = torch.rand(N) * T
    return x

def u(x):
    c = 1/(2*np.pi*(sigma**2 + 2*D*x[3]))**(3/2)
    e = torch.exp(-(x[0]**2 + x[1]**2 + x[2]**2)/(2*(sigma**2 + 2*D*x[3])))
    return c * e

# Parameters for training
# To load a pretrained model, set the layers like one of the saved files.
layers = [4, 32, 32, 32, 32, 32, 1]
activation_func = nn.Sigmoid
learning_rate = 5e-3
num_epochs = 10000
min_loss = 1e-8 # indicates when the model should stop learning
target_f = u
l_IC = 10 # indicates how important the initial condition is for the loss.

def L_PDE(u_pred):
    # Diffusion loss
    grad = torch.autograd.grad(
                outputs=u_pred,
                inputs=train_x,
                grad_outputs=torch.ones_like(u_pred),    
                create_graph=True,
            )[0]
    
    d_2 = [] # is [d**2u/dx**2, d**2u/dy**2, d**2u/dz**2]
    for j in range(3):
        d2 = torch.autograd.grad(
            outputs=grad[:, j],
            inputs=train_x,
            grad_outputs=torch.ones_like(grad[:, j]),
            create_graph=True,
        )[0]                
        d_2.append(d2[:, j])

    d_2 = torch.stack(d_2, dim=1)

    R = grad[:, 3] - D * (d_2[:, 0] + d_2[:, 1] + d_2[:, 2])
    return 1/N * torch.sum(R**2)

# The used Loss function for the Diffusion equation
def loss_fn(u_pred):
    x_0 = sample_x(N)
    x_0[:, 3] = 0
    u_0 = model(x_0).squeeze()

    L_IC = 1/N * torch.sum((u_0 - 1/((2*torch.pi*(sigma**2))**(3/2)) * torch.exp(-(x_0[:, 0]**2 + x_0[:, 1]**2 + x_0[:, 2]**2)/(2*(sigma**2))))**2)
    return L_PDE(u_pred) + l_IC * L_IC


x = torch.tensor(np.linspace(-L, L, N), requires_grad=True)
y = torch.tensor(np.linspace(-L, L, N), requires_grad=True)
z = torch.tensor(np.linspace(-L, L, N), requires_grad=True)
t = torch.tensor(np.linspace(0, T, N), requires_grad=True)

# Initialising model
model = NeuralNetwork(layers_dim=layers, activation_func=activation_func)
# if a model with the same dimensions already exists and is saved, load:
try:
    loaded_model = torch.load(save_dir / f"diffusion_model_{layers}.pt")
    if(loaded_model is not None):
        model.load_state_dict(loaded_model)
        # Parameters can be changed here to continue training the model
        num_epochs = 10000 # Set 0 to not continue training the model
        learning_rate = 1e-5
        l_IC = 100
except FileNotFoundError:
    print("No saved model found. Training a new model.")
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# initializing running variables
epoch = 1
loss = np.inf
# Training loop
while (epoch < num_epochs and loss > min_loss):
    train_x = sample_x(N)
    train_x.requires_grad_(True)
    u_pred = model(train_x).squeeze()
    u_target = u(train_x.T.detach())
    loss = loss_fn(u_pred)
    if(epoch % (num_epochs // 10) == 0):
        print(f"Diff_equation: {loss:.2e}, loss: {nn.MSELoss()(u_pred, u_target):.2e} progress:{(epoch/num_epochs):.2f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    epoch += 1

# Tracking the elapsed time
elapsed = time.perf_counter() - start
print(f"Training took {elapsed:.2f} seconds")

N_test = 10000
end_loss = nn.MSELoss()(model(sample_x(N_test)).squeeze(), u(sample_x(N_test).T.detach()))**(1/2)

# Saving the models parameters, since an accurate evaluation takes a long training time, the model is saved and can be loaded for evaluation
save_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), save_dir / f"diffusion_model_{layers}.pt")

# Plots
info = (
    f"Computation time: {elapsed:.1f} s\n"
    f"RMSE: {end_loss:.2e}\n"
    f"Layers: {layers}\n"
    f"N_test: {N_test}\n"
    f"Epochs: {epoch}\n"
    f"lambda: {l_IC}"

)

times = torch.linspace(0, 1, 10)
n_plot = 200
s = torch.linspace(-L, L, n_plot)
vmax = (2*np.pi*sigma**2)**(-1.5)   # Maximum der exakten Lösung bei t = 0
titles = ["u(x, 0, 0, t)", "u(0, y, 0, t)", "u(0, 0, z, t)"]
labels = ["x", "y", "z"]

def evaluate_line(dim, T_s):
    pts = torch.zeros(n_plot, 4)
    pts[:, dim] = s
    pts[:, 3] = T_s
    with torch.no_grad():
        u_nn = model(pts).squeeze()
        u_ex = u(pts.T)
    return u_nn.numpy(), u_ex.numpy()

# First image
fig, axs = plt.subplots(1, 4, figsize=(18, 4.5), sharey=True,
                        width_ratios=[1, 1, 1, 0.45], layout="constrained")
info_ax, axs = axs[3], axs[:3]
info_ax.axis("off")
info_ax.text(
    0.0, 0.5, info,
    transform=info_ax.transAxes,
    va="center", ha="left", fontsize=11, family="monospace",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)
lines = []
for dim, ax in enumerate(axs):
    u_nn0, u_ex0 = evaluate_line(dim, times[0])
    l_nn, = ax.plot(s.numpy(), u_nn0, label="NN")
    l_ex, = ax.plot(s.numpy(), u_ex0, "--", label="exakt")
    lines.append((l_nn, l_ex))
    # ax.plot(train_x.detach().numpy()[:, dim], 0.001 * np.ones_like(train_x.detach().numpy()), "o", label="train", alpha=0.2)
    ax.set_title(titles[dim])
    ax.set_xlabel(labels[dim])
    ax.set_xlim(-L, L)
    ax.set_ylim(-0.1*vmax, 1.1*vmax)
    ax.grid()
    ax.legend()
axs[0].set_ylabel("u")
title = fig.suptitle("")

# Animation
def update(k):
    artists = []
    for dim, (l_nn, l_ex) in enumerate(lines):
        u_nn_k, u_ex_k = evaluate_line(dim, times[k])
        l_nn.set_ydata(u_nn_k)
        l_ex.set_ydata(u_ex_k)
        artists += [l_nn, l_ex]
    title.set_text(f"t = {times[k].item():.2f} s")
    return artists + [title]
save_dir = Path(r"C:\_TU_GRAZ\comp_physics\project_2\images_task_3")
anim = FuncAnimation(fig, update, frames=len(times), interval=300)
anim.save(save_dir / f"diffusion{layers}_l={l_IC}.gif", writer="pillow", fps=3)

plt.show()