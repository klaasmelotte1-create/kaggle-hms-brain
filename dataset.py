import os
import gc
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor


def apply_spec_augment(spec_data, freq_mask_max=0.10, time_mask_max=0.15):
    augmented = spec_data.copy()
    # Ondersteuning voor 3D-vorm (4 kanalen, 100 frequenties, 300 tijdstappen)
    _, freqs, tijd = augmented.shape

    f_mask_len = int(np.random.uniform(0, freq_mask_max * freqs))
    f_start = np.random.randint(0, freqs - f_mask_len)
    augmented[:, f_start : f_start + f_mask_len, :] = 0

    t_mask_len = int(np.random.uniform(0, time_mask_max * tijd))
    t_start = np.random.randint(0, tijd - t_mask_len)
    augmented[:, :, t_start : t_start + t_mask_len] = 0

    return augmented


class HMSSpectrogramDataset(Dataset):
    def __init__(self, metadata_df, spectrogram_dir, is_train=False):
        label_cols = ['seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']

        if is_train and 'eeg_id' in metadata_df.columns:
            # SLIMME WINST: sorteer eerst op hoogste aantal stemmen vóór ontdubbelen op eeg_id
            df = (
                metadata_df.assign(_total_votes=metadata_df[label_cols].sum(axis=1))
                .sort_values('_total_votes', ascending=False, kind='mergesort')
                .drop_duplicates(subset=['eeg_id'])
                .drop(columns=['_total_votes'])
                .reset_index(drop=True)
            )
        else:
            df = metadata_df.reset_index(drop=True)

        self.is_train = is_train

        # Labels en totaalaantal stemmen eenmalig opslaan als NumPy-arrays
        if all(col in df.columns for col in label_cols):
            votes = df[label_cols].values.astype(np.float32)
            totals = votes.sum(axis=1, keepdims=True)
            self.total_votes = totals.squeeze(1)
            self.labels = np.where(totals > 0, votes / np.maximum(totals, 1e-6), votes)
        else:
            self.total_votes = np.zeros(len(df), dtype=np.float32)
            self.labels = np.zeros((len(df), len(label_cols)), dtype=np.float32)

        unique_ids = df['spectrogram_id'].unique()
        print(f"Laden van {len(unique_ids)} unieke spectrogrammen en voorbereiden van {len(df)} crops...")

        def load_single(spec_id):
            file_path = os.path.join(spectrogram_dir, f"{spec_id}.parquet")
            spec_df = pd.read_parquet(file_path).fillna(0)
            spec_data = spec_df.drop(columns=['time']).values if 'time' in spec_df.columns else spec_df.values
            return spec_id, np.log1p(spec_data.T).astype(np.float32)

        raw_specs = {}
        with ThreadPoolExecutor(max_workers=8) as executor:
            for spec_id, data in executor.map(load_single, unique_ids):
                raw_specs[spec_id] = data

        # Pre-alloceer één compacte float16 NumPy-array (~3.8 GB in plaats van ~8 GB)
        n_samples = len(df)
        vaste_breedte = 300
        self.crops = np.zeros((n_samples, 4, 100, vaste_breedte), dtype=np.float16)

        spec_ids = df['spectrogram_id'].values
        offsets_sec = (
            df['spectrogram_label_offset_seconds'].fillna(0).values
            if 'spectrogram_label_offset_seconds' in df.columns
            else np.zeros(n_samples)
        )

        for i in range(n_samples):
            full_spec = raw_specs[spec_ids[i]]
            offset = int(offsets_sec[i] // 2) if offsets_sec[i] > 0 else 0
            crop = full_spec[:, offset : offset + vaste_breedte]

            if crop.shape[1] < vaste_breedte:
                pad_width = vaste_breedte - crop.shape[1]
                crop = np.pad(crop, ((0, 0), (0, pad_width)), mode='constant')

            # Per-sample z-score normalisatie en clipping tegen meetartefacten
            mean = crop.mean()
            std = crop.std() + 1e-6
            crop = np.clip((crop - mean) / std, -10.0, 10.0)

            # Herschik (400, 300) naar 4 aparte hersenregio-kanalen (4, 100, 300)
            self.crops[i] = crop.reshape(4, 100, vaste_breedte).astype(np.float16)

        # Ruim de volledige ruwe opnames direct op uit het werkgeheugen
        del raw_specs
        gc.collect()
        print("float16 crop-caching voltooid!")

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        spec_data = self.crops[idx].astype(np.float32)

        if self.is_train and np.random.rand() < 0.5:
            spec_data = apply_spec_augment(spec_data)

        return torch.from_numpy(spec_data), torch.from_numpy(self.labels[idx])