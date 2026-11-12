import pandas as pd

# Pad naar je gedownloade bestand
csv_path = "data/train.csv"

# Lees de CSV in een Pandas DataFrame
df = pd.read_csv(csv_path)

# Print de dimensies en de eerste 5 rijen om te checken
print(f"De dataset heeft {df.shape[0]} rijen en {df.shape[1]} kolommen.")
print("\nEerste 5 rijen:")
print(df.head())