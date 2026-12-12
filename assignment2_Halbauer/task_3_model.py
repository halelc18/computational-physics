from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(self, layers_dim, activation_func):
        super().__init__()
        self.layers_dim = layers_dim
        layers = []
        n_prev = layers_dim[0]

        for i in range(1, len(layers_dim)):
            layer = nn.Linear(n_prev, layers_dim[i])
            layers.append(layer)
            if(i != (len(layers_dim) - 1)):
                layers.append(activation_func())
            n_prev = layers_dim[i]
    
        self.layers = nn.Sequential(*layers)
        print(self.layers)
    
    def forward(self, x):
        return self.layers(x)

