
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/UCI HAR Dataset")

X_train = pd.read_csv(DATA_DIR / "train/X_train.txt", sep=r"\s+", header=None)
X_test = pd.read_csv(DATA_DIR / "test/X_test.txt", sep=r"\s+", header=None)

y_train = pd.read_csv(DATA_DIR / "train/y_train.txt", header=None)
y_test = pd.read_csv(DATA_DIR / "test/y_test.txt", header=None)

features = pd.read_csv(DATA_DIR / "features.txt", sep=r"\s+", header=None)

print("TRAINING FEATURES:", X_train.shape)
print("TESTING FEATURES:", X_test.shape)
print("TRAINING LABELS:", y_train.shape)
print("TESTING LABELS:", y_test.shape)
print("FEATURE NAMES:", features.shape)

print("\nACTIVITY LABEL COUNTS:")
print(y_train[0].value_counts().sort_index())

print("\nMISSING VALUES:", X_train.isnull().sum().sum())
