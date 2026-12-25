# step1_load_data.py
# requires: pandas>=2.1, numpy>=1.26

import pandas as pd
import numpy as np

# Load the dataset into a DataFrame
df = pd.read_csv("data/california_housing.csv", float_precision="round_trip")

# Rename target column for clarity
df = df.rename(columns={"MedHouseVal": "median_house_value"})

print("Shape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic statistics:")
print(df.describe().round(2))
