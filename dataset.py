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
    augmented[f_start: f_start + f_mask_len, :] = 0

    t_mask_len = int(np.random.uniform(0, time_mask_max * tijd))
    t_start = np.random.randint(0, tijd - t_mask_len)
    augmented[:, t_start: t_start + t_mask_len] = 0

    return augmented


class HMSSpectrogramDataset(Dataset):
    def __init__(self, metadata_df, spectrogram_dir, is_train=False):
        # 1. Ontdubbel overlappende tijdvensters per opname (eeg_id) tijdens training
        if is_train and 'eeg_id' in metadata_df.columns:
            self.df = metadata_df.drop_duplicates(subset=['eeg_id']).reset_index(drop=True)
        else:
            self.df = metadata_df.reset_index(drop=True)

        self.spectrogram_dir = spectrogram_dir
        self.label_cols = ['seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']
        self.is_train = is_train
        self.cache = {}

        unique_ids = self.df['spectrogram_id'].unique()
        print(f"Laden van {len(unique_ids)} unieke spectrogrammen in RAM ({len(self.df)} unieke opnames)...")

        def load_single(spec_id):
            file_path = os.path.join(self.spectrogram_dir, f"{spec_id}.parquet")
            spec_df = pd.read_parquet(file_path).fillna(0)
            spec_data = spec_df.drop(columns=['time']).values if 'time' in spec_df.columns else spec_df.values

            # Bewaar de volledige tijdsas in RAM zodat elke eeg_id zijn eigen offset kan uitsnijden
            spec_data = np.log1p(spec_data.T)
            return spec_id, spec_data.astype(np.float32)

        with ThreadPoolExecutor(max_workers=8) as executor:
            for spec_id, data in executor.map(load_single, unique_ids):
                self.cache[spec_id] = data
        print("RAM-caching voltooid!")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        full_spec = self.cache[row['spectrogram_id']]

        # 2. Snijd exact het 10-minutenvenster (300 stappen van 2 sec) uit vanaf de offset
        offset_sec = row.get('spectrogram_label_offset_seconds', 0)
        offset = int(offset_sec // 2) if pd.notna(offset_sec) and offset_sec > 0 else 0

        vaste_breedte = 300
        spec_data = full_spec[:, offset: offset + vaste_breedte]

        huidige_breedte = spec_data.shape[1]
        if huidige_breedte < vaste_breedte:
            padding = np.zeros((spec_data.shape[0], vaste_breedte - huidige_breedte), dtype=np.float32)
            spec_data = np.concatenate([spec_data, padding], axis=1)

        if self.is_train and np.random.rand() < 0.5:
            spec_data = apply_spec_augment(spec_data)

        image = torch.tensor(spec_data, dtype=torch.float32).unsqueeze(0)

        votes = row[self.label_cols].values.astype(float)
        total_votes = votes.sum()
        probs = votes / total_votes if total_votes > 0 else votes

        return image, torch.tensor(probs, dtype=torch.float32)