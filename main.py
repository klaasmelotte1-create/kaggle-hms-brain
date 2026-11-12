import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Data inladen
df = pd.read_csv("data/train.csv")
spec_id = 100277663  # VERVANG DIT DOOR JOUW BESTAND
spec_df = pd.read_parquet(f"data/train_spectrograms/{spec_id}.parquet")

# 2. Data voorbereiden voor de plot
# Vul ontbrekende waarden op met 0 (een vereiste voordat een model hiermee kan werken)
spec_df = spec_df.fillna(0)

# Verwijder de 'time' kolom, we willen alleen de intensiteit van de frequenties plotten
if 'time' in spec_df.columns:
    spec_data = spec_df.drop(columns=['time']).values
else:
    spec_data = spec_df.values

# We transponeren (.T) de matrix zodat tijd op de x-as staat en frequentie op de y-as
plot_data = spec_data.T

# NIEUW: Logaritmische schaling toepassen
# (np.log1p berekent log(1 + x), wat voorkomt dat de code vastloopt op log(0))
plot_data = np.log1p(plot_data)

# 3. Het spectrogram plotten als een heatmap
plt.figure(figsize=(14, 6))
# cmap='jet' geeft de klassieke thermische kleuren (blauw=laag, rood=hoog)
plt.imshow(plot_data, aspect='auto', origin='lower', cmap='jet')

plt.colorbar(label='Intensiteit')
plt.title(f'HMS Spectrogram (ID: {spec_id})')
plt.ylabel('Frequenties (achtereenvolgens: LL, RL, LP, RP)')
plt.xlabel('Tijdstappen (vensters van 2 seconden)')
plt.tight_layout()
plt.show()