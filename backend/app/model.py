import torch.nn as nn
import torch

class MyModel(nn.Module):
    def __init__(self, input_dim=5, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max(16, hidden//2)),
            nn.ReLU(),
            nn.Linear(max(16, hidden//2), 1),
            nn.Sigmoid()  # salida probabilidad de impacto (0..1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
