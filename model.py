import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleSpectrogramCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(SimpleSpectrogramCNN, self).__init__()
        # AANPASSING 1: 4 invoerkanalen voor de 4 hersenregio's (LL, RL, LP, RP)
        self.conv1 = nn.Conv2d(in_channels=4, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((10, 10))
        self.dropout = nn.Dropout(p=0.25)

        self.fc1 = nn.Linear(3200, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x