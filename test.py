import os
import torch
import numpy as np
import pandas as pd

print("Start voorspellingen op de testset...")

test_df = pd.read_csv("/kaggle/input/competitions/hms-harmful-brain-activity-classification/test.csv")
test_dir = "/kaggle/input/competitions/hms-harmful-brain-activity-classification/test_spectrograms"

predictions = []
model.eval()

with torch.no_grad():
    for idx in range(len(test_df)):
        spec_id = test_df.iloc[idx]['spectrogram_id']
        file_path = os.path.join(test_dir, f"{spec_id}.parquet")

        spec_df = pd.read_parquet(file_path).fillna(0)
        spec_data = spec_df.drop(columns=['time']).values if 'time' in spec_df.columns else spec_df.values
        spec_data = np.log1p(spec_data.T)

        vaste_breedte = 300
        huidige_breedte = spec_data.shape[1]
        if huidige_breedte < vaste_breedte:
            padding = np.zeros((spec_data.shape[0], vaste_breedte - huidige_breedte))
            spec_data = np.concatenate([spec_data, padding], axis=1)
        elif huidige_breedte > vaste_breedte:
            spec_data = spec_data[:, :vaste_breedte]

        # AANPASSING 2: identieke z-score normalisatie en clipping als tijdens training
        mean = spec_data.mean()
        std = spec_data.std() + 1e-6
        spec_data = np.clip((spec_data - mean) / std, -10.0, 10.0)

        # AANPASSING 1: herschik naar (1 batch, 4 kanalen, 100 frequenties, 300 tijdstappen)
        spec_data = spec_data.reshape(4, 100, vaste_breedte)
        image = torch.tensor(spec_data, dtype=torch.float32).unsqueeze(0).to(device)

        output = model(image)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]

        predictions.append([test_df.iloc[idx]['eeg_id']] + probs.tolist())

cols = ['eeg_id', 'seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']
submission_df = pd.DataFrame(predictions, columns=cols)

submission_df.to_csv("submission.csv", index=False)
print("Voorspellingen succesvol opgeslagen in submission.csv!")