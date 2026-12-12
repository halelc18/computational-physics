import numpy as np
from task_1 import *
import torch
import matplotlib.pyplot as plt
import time
from pathlib import Path
from Sin import Sin
from scipy.signal import sawtooth
# This File is extra because the Ansatz to solve this problem is very different
# In this file, the model is trained to learn a Fourier series of the target function
# Used to track the process-time
start = time.perf_counter()

def target_f(x):
    return np.sin(x) + 0.5 * np.cos(2*x) - np.cos(3*x)
    # Function to test the accuracy for harder periodic functions
    # return (
    #     np.sin(x)
    #     + 0.5 * np.cos(2*x)
    #     - np.cos(3*x)
    #     + 0.8 * np.sin(5*x + 1.3) * np.cos(x)      # product of harmonics with phase shift
    #     + np.exp(np.cos(x)) * np.sin(2*x) / 3      # exponential modulation
    #     + np.sin(np.sin(4*x))                      # nested sine (generates many overtones)
    #     + 0.3 * np.cos(7*x) * np.sin(3*x)**2       # high-frequency term with squared envelope
    #     + np.tanh(2*np.sin(x) + np.cos(6*x))       # saturating nonlinearity
    #     + 0.4 * np.abs(np.sin(1.5*x))              # non-smooth kinks
    # )

# Parameters for training
layers = [1, 200, 1]
num_x_train = 1000
num_x_plot = 1024
num_epochs = 1000
activation_func = Sin
learning_rate = 1e-2
min_loss = 1e-6 # indicates when the model should stop learning

# Generating the x-values for training
x = torch.from_numpy(np.linspace(-np.pi, np.pi, num_x_train)).float().unsqueeze(1)

for i in range(0, 1):
    # Initialising model
    model = NeuralNetwork(layers_dim=layers, activation_func=activation_func)
    loss_fn = nn.MSELoss() 
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


    # This sets the initial parameters of the network
    # With the used method, the model could not reliably find a good minimum with random initial conditions
    # With these initial conditions, it is ensured that the model has orthogonal base functions
    with torch.no_grad():
        model.layers[0].weight.copy_(torch.arange(0, len( model.layers[0].weight), dtype=torch.float32).reshape(model.layers[0].weight.shape))
        model.layers[0].bias.zero_()
    # Disables learning the frequencies of the Sin() activation function, this way we have the fourier series
    # If enabled, model might find a local minimum, where it is then stuck
    model.layers[0].weight.requires_grad = False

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
x_plot = torch.from_numpy(np.linspace(-6*np.pi, 6*np.pi, num_x_plot)).float().unsqueeze(1)

info = (
    f"Computation time: {elapsed:.1f} s\n"
    f"Error: {loss:.2e}\n"
    f"Layers: {layers}\n"
    f"Samples: {num_x_train}\n"
    f"Epochs: {epoch}"

)
plt.title("Model fit / Sin")
plt.text(
    0.02, 0.98, info,
    transform=plt.gca().transAxes,  # (0,0) = bottom left, (1,1) = top right
    va="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)
plt.plot(x_plot.numpy(), model(x_plot).detach().numpy(), label="estimated")
plt.plot(x_plot, target_f(x_plot), label ="target")
plt.grid()
plt.tight_layout()
plt.legend()
plt.xlabel("x")
plt.ylabel("y")

save_dir = Path(r"C:\_TU_GRAZ\comp_physics\project_2\images_task_2")
save_dir.mkdir(parents=True, exist_ok=True)  # creates the folder if it's missing
plt.savefig(save_dir / f"Sin_{layers}.png", dpi=300, bbox_inches="tight")


plt.show()