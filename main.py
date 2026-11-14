import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

# 1. Dataset inladen (wordt in ~45 sec volledig in RAM gecachet)
df = pd.read_csv("/kaggle/input/competitions/hms-harmful-brain-activity-classification/train.csv")

dataset = HMSSpectrogramDataset(
    metadata_df=df,
    spectrogram_dir="/kaggle/input/competitions/hms-harmful-brain-activity-classification/train_spectrograms",
    is_train=True
)

dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)

# 2. Hardware bepalen
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Trainen op: {device}")

# 3. Model, Loss, Optimizer en Scheduler
num_epochs = 4
model = SimpleSpectrogramCNN(num_classes=6).to(device)

criterion = nn.KLDivLoss(reduction='batchmean')
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

# 4. De Trainingsloop over 4 epochs
print(f"Start Kaggle training voor {num_epochs} epochs...")
model.train()

for epoch in range(num_epochs):
    running_loss = 0.0
    current_lr = optimizer.param_groups[0]['lr']
    print(f"\n--- Epoch {epoch + 1}/{num_epochs} (lr: {current_lr:.6f}) ---")

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)

        log_probs = F.log_softmax(outputs, dim=1)
        loss = criterion(log_probs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 500 == 0:
            print(f"Epoch {epoch + 1} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")

    scheduler.step()
    avg_loss = running_loss / len(dataloader)
    print(f"Einde Epoch {epoch + 1} | Gemiddelde Loss: {avg_loss:.4f}")

print("\nTraining voltooid!")