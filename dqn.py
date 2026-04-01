import torch
import torch.nn as nn

class DQN(nn.Module):   
    #input dim,o/p dim, hidden layer size
    def __init__(self, state_dim=12, output_dim=2, hidden_dim=256):
        super(DQN, self).__init__()

        self.model=nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),      
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.model(x)    
        