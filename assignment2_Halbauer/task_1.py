from torch import cos, nn, sin
import torch
from Sin import Sin

class NeuralNetwork(nn.Module):
    def __init__(self, layers_dim, activation_func, periodic=False):
        super().__init__()
        self.layers_dim = layers_dim
        self.periodic = periodic
        layers = []
        n_prev = 2 * layers_dim[0] if periodic else layers_dim[0]
        
        for i in range(1, len(layers_dim)):
            layer = nn.Linear(n_prev, layers_dim[i])
            layers.append(layer)
            if(i != (len(layers_dim) - 1)):
                layers.append(activation_func())
            n_prev = layers_dim[i]

        self.layers = nn.Sequential(*layers)
        print(self.layers)
    
    def forward(self, x):
        if self.periodic:
            x = torch.cat((sin(x), cos(x)), dim=1)
        return self.layers(x)

