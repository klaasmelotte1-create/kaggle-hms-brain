import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

# LET OP: We importeren NIET meer vanuit lokale bestanden,
# omdat HMSSpectrogramDataset en SimpleSpectrogramCNN al in de vorige cellen zijn gedefinieerd.
# Zorg dat SimpleSpectrogramCNN is geüpdatet met de nn.Dropout(p=0.5) laag!

# 1. Dataset inladen
df = pd.read_csv("/kaggle/input/competitions/hms-harmful-brain-activity-classification/train.csv")

# --- AANGEPAST: is_train=True toegevoegd zodat SpecAugment wordt toegepast ---
dataset = HMSSpectrogramDataset(
    metadata_df=df,
    spectrogram_dir="/kaggle/input/competitions/hms-harmful-brain-activity-classification/train_spectrograms",
    is_train=True
)

dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Hardware bepalen
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Trainen op: {device}")

# 3. Model initialiseren en naar GPU sturen
model = SimpleSpectrogramCNN(num_classes=6).to(device)

criterion = nn.KLDivLoss(reduction='batchmean')
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. De Trainingsloop
print("Start Kaggle training op de volledige dataset...")

# model.train() zorgt er nu automatisch voor dat je Dropout-laag actief is!
model.train()

for batch_idx, (images, labels) in enumerate(dataloader):
    # CRUCIAAL: Stuur de data naar de GPU (cuda)!
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)

    log_probs = F.log_softmax(outputs, dim=1)
    loss = criterion(log_probs, labels)

    loss.backward()
    optimizer.step()

    # Print elke 100 batches een update om het overzichtelijk te houden
    if batch_idx % 100 == 0:
        print(f"Batch {batch_idx} verwerkt | Loss: {loss.item():.4f}")

print("Training voltooid!")