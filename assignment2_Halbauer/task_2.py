import numpy as np
from task_1 import *
import torch
import matplotlib.pyplot as plt
import time
from pathlib import Path
from Sin import Sin

# Used to track the process-time
start = time.perf_counter()

def f_periodic(x):
    return np.sin(x) + 0.5 * np.cos(2*x) - np.cos(3*x)
    
def f_abs(x):
    return np.abs(x)

# Parameters for training
layers = [1, 64, 1]
num_x_train = 100
num_x_plot = 1024
activation_func = nn.Tanh
learning_rate = 1e-3
num_epochs = 1000 # max number of epochs
min_loss = 1e-8 # indicates when the model should stop learning
target_f = f_periodic

# Generating the x-values for training
x = torch.from_numpy(np.linspace(-np.pi, np.pi, num_x_train)).float().unsqueeze(1)


for i in range(0, 1):
    # Initialising model
    # If periodic = True, x -> (sin(x), cos(x))
    model = NeuralNetwork(layers_dim=layers, activation_func=activation_func, periodic=True)
    loss_fn = nn.MSELoss() 
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Used for stopping criteria
    epoch = 1
    loss = np.inf
    while (epoch < num_epochs and loss > min_loss):
        y_pred = model(x)
        y_target = target_f(x)
        loss = loss_fn(y_pred, y_target)
        if(epoch % (num_epochs // 10) == 0):
            print(f"loss:{loss:.2e}, progress:{epoch/num_epochs}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch += 1

# Tracking the elapsed time
elapsed = time.perf_counter() - start
print(f"Training took {elapsed:.2f} seconds")

# Plots
x_plot = torch.from_numpy(np.linspace(-2*np.pi, 2*np.pi, num_x_plot)).float().unsqueeze(1)

info = (
    f"Computation time: {elapsed:.1f} s\n"
    f"Error: {loss:.2e}\n"
    f"Layers: {layers}\n"
    f"Samples: {num_x_train}\n"
    f"Epochs: {epoch}"

)
plt.title("Model fit / Sin_cos")
plt.text(
    0.02, 0.98, info,
    transform=plt.gca().transAxes,
    va="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)
plt.plot(x_plot.numpy(), model(x_plot).detach().numpy(), label="estimated")
plt.plot(x_plot, target_f(x_plot), label ="target")
plt.grid()
plt.tight_layout()
plt.xlabel("x")
plt.ylabel("y")

save_dir = Path(r"C:\_TU_GRAZ\comp_physics\project_2\images_task_2")
save_dir.mkdir(parents=True, exist_ok=True)  # creates the folder if it's missing
plt.savefig(save_dir / f"Sin_cos{layers}.png", dpi=300, bbox_inches="tight")


plt.show()