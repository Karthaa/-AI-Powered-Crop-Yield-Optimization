import pandas as pd

data = pd.read_csv("crop_yield.csv")
print("\nFirst 5 rows:\n", data.head())
print("\nColumn names:\n", data.columns)
