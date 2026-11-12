import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

# Importeer de bestanden die je net zelf hebt geschreven
from dataset import HMSSpectrogramDataset
from model import SimpleSpectrogramCNN

# 1. Lokale data inladen en filteren
df = pd.read_csv("data/train.csv")
lokale_ids = [100277663, 1000317312, 1000381196]  # VUL HIER JE EIGEN GEDOWNLOADE ID'S IN
lokale_df = df[df['spectrogram_id'].isin(lokale_ids)]

# 2. Dataset en DataLoader initialiseren
dataset = HMSSpectrogramDataset(metadata_df=lokale_df, spectrogram_dir="data/train_spectrograms")

# De DataLoader hakt de data in groepjes van 2 en schudt ze (shuffle)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

# 3. Model, Loss en Optimizer klaarzetten
model = SimpleSpectrogramCNN(num_classes=6)

# Kaggle gebruikt KL Divergence als metric, dus we trainen daar direct op
criterion = nn.KLDivLoss(reduction='batchmean')

# De 'Adam' optimizer gaat de gewichten van het netwerk updaten (leren)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. De Trainingsloop
print("Start lokale training (1 epoch)...")
model.train()  # Zet het model in 'leer-modus'

for batch_idx, (images, labels) in enumerate(dataloader):
    # A: Maak het 'geheugen' van de optimizer leeg
    optimizer.zero_grad()

    # B: Laat het model een voorspelling doen
    outputs = model(images)

    # C: Zet ruwe output om naar log-kansen (een vereiste voor KLDivLoss in PyTorch)
    log_probs = F.log_softmax(outputs, dim=1)

    # D: Bereken hoeveel de voorspelling afweek van de expert-labels (foutmarge)
    loss = criterion(log_probs, labels)

    # E: Pas de wiskundige gewichten in het model aan om beter te worden (backpropagation)
    loss.backward()
    optimizer.step()

    print(f"Batch {batch_idx + 1} verwerkt! Huidige foutmarge (Loss): {loss.item():.4f}")

print("Pipeline succesvol getest! Klaar voor Kaggle.")