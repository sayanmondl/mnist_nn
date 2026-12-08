import torch.nn as nn
import torch


class DigitMLP(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)

class DigitCNN(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=kernel_size), #(16, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(2), #(16, 13, 13)
            
            nn.Conv2d(16, 32, kernel_size=kernel_size), #(32, 11, 11)
            nn.ReLU(),
            nn.MaxPool2d(2), #(32, 5, 5)
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(800, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc_layers(x)
        return x