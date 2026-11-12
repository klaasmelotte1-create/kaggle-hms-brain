import pandas as pd

# 1. Laad de overkoepelende metadata
df = pd.read_csv("data/train.csv")

# 2. Definieer de ID van het gedownloade bestand (VERVANG DIT DOOR JOUW GETAL)
spec_id = 1000381196

# 3. Lees het specifieke spectrogram in
# (Elke kolom is een frequentieband, elke rij is een tijdstip)
spec_df = pd.read_parquet(f"data/train_spectrograms/{spec_id}.parquet")

# 4. Koppel de data: filter de grote tabel op precies dit spectrogram
gekoppelde_metadata = df[df['spectrogram_id'] == spec_id]

print(f"Spectrogram {spec_id} ingeladen! Vorm: {spec_df.shape} (Tijdstappen x Frequenties)")

# Print de labels (expert stemmen) die bij dit signaal horen
print("\nDe expert-labels voor dit specifieke signaal:")
print(gekoppelde_metadata[['seizure_vote', 'lpd_vote', 'gpd_vote', 'lrda_vote', 'grda_vote', 'other_vote']].head())