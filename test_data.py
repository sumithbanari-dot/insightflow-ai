
from src.data_loader import load_all_data

data = load_all_data()

for name, df in data.items():
    print("\nDataset:", name)
    print("Shape:", df.shape)
    print(df.head(2))
