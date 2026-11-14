import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor


def apply_spec_augment(spec_data, freq_mask_max=0.10, time_mask_max=0.15):
    augmented = spec_data.copy()
    freqs, tijd = augmented.shape

    f_mask_len = int(np.random.uniform(0, freq_mask_max * freqs))
    f_start = np.random.randint(0, freqs - f_mask_len)
    augmented[f_start : f_start + f_mask_len, :] = 0

    t_mask_len = int(np.random.uniform(0, time_mask_max * tijd))
    t_start = np.random.randint(0, tijd - t_mask_len)
    augmented[:, t_start : t_start + t_mask_len] = 0

    return augmented


class HMSSpectrogramDataset(Dataset):
    def __init__(self, metadata_df, spectrogram_dir, is_train=False):
        self.df = metadata_df.reset_index(drop=True)
        self.spectrogram_dir = spectrogram_dir
        self.label_cols = ['seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']
        self.is_train = is_train
        self.cache = {}

        unique_ids = self.df['spectrogram_id'].unique()
        print(f"Laden van {len(unique_ids)} unieke spectrogrammen in RAM...")

        def load_single(spec_id):
            file_path = os.path.join(self.spectrogram_dir, f"{spec_id}.parquet")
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

            return spec_id, spec_data.astype(np.float32)

        with ThreadPoolExecutor(max_workers=8) as executor:
            for spec_id, data in executor.map(load_single, unique_ids):
                self.cache[spec_id] = data
        print("RAM-caching voltooid!")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        spec_data = self.cache[row['spectrogram_id']]

        if self.is_train and np.random.rand() < 0.5:
            spec_data = apply_spec_augment(spec_data)

        image = torch.tensor(spec_data, dtype=torch.float32).unsqueeze(0)

        votes = row[self.label_cols].values.astype(float)
        total_votes = votes.sum()
        probs = votes / total_votes if total_votes > 0 else votes

        return image, torch.tensor(probs, dtype=torch.float32)