import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class HMSSpectrogramDataset(Dataset):
    def __init__(self, metadata_df, spectrogram_dir):
        # Reset de index om te voorkomen dat we gaten in de telling hebben
        self.df = metadata_df.reset_index(drop=True)
        self.spectrogram_dir = spectrogram_dir
        self.label_cols = ['seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']

    def __len__(self):
        # Vertelt PyTorch hoeveel voorbeelden er in totaal zijn
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        spec_id = row['spectrogram_id']

        # 1. Parquet bestand inladen
        file_path = os.path.join(self.spectrogram_dir, f"{spec_id}.parquet")
        spec_df = pd.read_parquet(file_path).fillna(0)

        if 'time' in spec_df.columns:
            spec_data = spec_df.drop(columns=['time']).values
        else:
            spec_data = spec_df.values

        # 2. Transponeren en Log-transformatie
        spec_data = np.log1p(spec_data.T)

        # --- NIEUW: Fix de dimensies naar exact 300 tijdstappen ---
        vaste_breedte = 300
        huidige_breedte = spec_data.shape[1]

        if huidige_breedte < vaste_breedte:
            # Aanvullen met nullen (padding) als het signaal te kort is
            padding = np.zeros((spec_data.shape[0], vaste_breedte - huidige_breedte))
            spec_data = np.concatenate([spec_data, padding], axis=1)
        elif huidige_breedte > vaste_breedte:
            # Afknippen (cropping) als het signaal te lang is
            spec_data = spec_data[:, :vaste_breedte]
        # -----------------------------------------------------------

        # 3. Omzetten naar PyTorch Tensor
        image = torch.tensor(spec_data, dtype=torch.float32).unsqueeze(0)

        # 4. Labels ophalen en normaliseren
        votes = row[self.label_cols].values.astype(float)
        total_votes = votes.sum()

        if total_votes > 0:
            probs = votes / total_votes
        else:
            probs = votes

        labels = torch.tensor(probs, dtype=torch.float32)

        return image, labels


if __name__ == "__main__":
    # Laad de CSV
    df = pd.read_csv("data/train.csv")

    # 1. Vul hier de getallen in van de bestanden die jij lokaal hebt gedownload!
    # (bijvoorbeeld de bestanden die we in main.py hebben getest)
    lokale_ids = [100277663, 1000317312, 1000381196]
    # 2. Filter de dataset zodat we alleen testen met data die echt op je laptop staat
    test_df = df[df['spectrogram_id'].isin(lokale_ids)]

    if len(test_df) == 0:
        print("Fout: De opgegeven ID's komen niet voor in train.csv!")
    else:
        # Initialiseer de dataset
        dataset = HMSSpectrogramDataset(metadata_df=test_df, spectrogram_dir="data/train_spectrograms")

        # Haal nu veilig het eerste item op
        image, label = dataset[0]

        print(f"Dataset bevat {len(dataset)} items in deze test.")
        print(f"Vorm van de input-tensor (image): {image.shape}")
        print(f"Gennormaliseerde labels (kansverdeling): {label}")