import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleSpectrogramCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(SimpleSpectrogramCNN, self).__init__()
        # 1. Convolutielagen: Zoeken naar patronen (lijnen, randen, pieken)
        # Invoer heeft 1 kanaal (net als een zwart-wit foto)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)

        # 2. Adaptive Pooling: Dwingt de 'afbeelding' naar een vaste grootte (10x10)
        # ongeacht hoe groot de originele spectrogram matrix was.
        self.adaptive_pool = nn.AdaptiveAvgPool2d((10, 10))

        # 3. Volledig verbonden lagen: Beslissen welke klasse het is
        # 32 (kanalen) * 10 * 10 (van de adaptive pool) = 3200
        self.fc1 = nn.Linear(3200, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Data stroomt door het netwerk
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)  # Maak er een platte lijst van getallen van

        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # Output is 6 getallen (scores voor elke klasse)
        return x


# Testblokje om te kijken of de wiskunde in het model klopt
if __name__ == "__main__":
    model = SimpleSpectrogramCNN()

    # Maak een willekeurige 'dummy' tensor om het spectrogram te simuleren
    # Vorm: (Batchgrootte, Kleurkanalen, Hoogte/Frequenties, Breedte/Tijdstappen)
    dummy_input = torch.randn(1, 1, 400, 300)

    output = model(dummy_input)
    print("Het model werkt! Output shape is:", output.shape)
    print("Ruwe voorspellingen (logits):", output)