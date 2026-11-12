import os
import pandas as pd
import numpy as np

print("Start voorspellingen op de testset...")

# 1. Test data inladen
test_df = pd.read_csv("/kaggle/input/competitions/hms-harmful-brain-activity-classification/test.csv")
test_dir = "/kaggle/input/competitions/hms-harmful-brain-activity-classification/test_spectrograms"

predictions = []

# 2. Zet het model in 'evaluatie'-modus (bevriest de gewichten, het leert nu niet meer)
model.eval()

# Gebruik torch.no_grad() om geheugen te besparen (backpropagation is uitgeschakeld)
with torch.no_grad():
    for idx in range(len(test_df)):
        spec_id = test_df.iloc[idx]['spectrogram_id']
        file_path = os.path.join(test_dir, f"{spec_id}.parquet")

        # A: Data inladen en voorbereiden
        spec_df = pd.read_parquet(file_path).fillna(0)

        if 'time' in spec_df.columns:
            spec_data = spec_df.drop(columns=['time']).values
        else:
            spec_data = spec_df.values

        spec_data = np.log1p(spec_data.T)

        # B: Dimensies forceren (300 tijdstappen)
        vaste_breedte = 300
        huidige_breedte = spec_data.shape[1]

        if huidige_breedte < vaste_breedte:
            padding = np.zeros((spec_data.shape[0], vaste_breedte - huidige_breedte))
            spec_data = np.concatenate([spec_data, padding], axis=1)
        elif huidige_breedte > vaste_breedte:
            spec_data = spec_data[:, :vaste_breedte]

        # C: Omzetten naar tensor (1 batch, 1 kanaal) en naar GPU sturen
        image = torch.tensor(spec_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        # D: Voorspelling maken en met Softmax omzetten naar percentages (0.0 tot 1.0)
        output = model(image)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]

        # eeg_id toevoegen aan de lijst met de 6 voorspelde kansen
        predictions.append([test_df.iloc[idx]['eeg_id']] + probs.tolist())

# 3. Opslaan in het vereiste Kaggle formaat
cols = ['eeg_id', 'seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']
submission_df = pd.DataFrame(predictions, columns=cols)

# Sla het bestand op zonder de indexkolom
submission_df.to_csv("submission.csv", index=False)
print("Voorspellingen succesvol opgeslagen in submission.csv!")