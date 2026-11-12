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