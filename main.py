import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

# 1. Dataset inladen
df = pd.read_csv("/kaggle/input/competitions/hms-harmful-brain-activity-classification/train.csv")

dataset = HMSSpectrogramDataset(
    metadata_df=df,
    spectrogram_dir="/kaggle/input/competitions/hms-harmful-brain-activity-classification/train_spectrograms",
    is_train=True
)

dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)

# 2. Hardware bepalen
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = (device.type == 'cuda')
print(f"Trainen op: {device} (Mixed Precision AMP: {use_amp})")

# 3. Model, Loss, Optimizer, Scheduler en AMP Scaler
# AANPASSING 4: opschalen naar 8 epochs zodat CosineAnnealingLR volledig kan convergeren
num_epochs = 8
model = SimpleSpectrogramCNN(num_classes=6).to(device)

criterion = nn.KLDivLoss(reduction='batchmean')
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

# AANPASSING 5: GradScaler voor snelle float16/float32 mixed precision training
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

# 4. De Trainingsloop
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

        # AANPASSING 5: forward pass en loss in mixed precision
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images)
            log_probs = F.log_softmax(outputs, dim=1)
            loss = criterion(log_probs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        if batch_idx % 250 == 0:
            print(f"Epoch {epoch + 1} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")

    scheduler.step()
    avg_loss = running_loss / len(dataloader)
    print(f"Einde Epoch {epoch + 1} | Gemiddelde Loss: {avg_loss:.4f}")

print("\nTraining voltooid!")