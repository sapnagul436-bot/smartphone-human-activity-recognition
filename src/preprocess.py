
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/UCI HAR Dataset")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load feature names
features = pd.read_csv(
    DATA_DIR / "features.txt",
    sep=r"\s+",
    header=None
)

feature_names = features[1].tolist()

# Load training data
X_train = pd.read_csv(
    DATA_DIR / "train/X_train.txt",
    sep=r"\s+",
    header=None
)
y_train = pd.read_csv(
    DATA_DIR / "train/y_train.txt",
    header=None
)[0]

# Load testing data
X_test = pd.read_csv(
    DATA_DIR / "test/X_test.txt",
    sep=r"\s+",
    header=None
)
y_test = pd.read_csv(
    DATA_DIR / "test/y_test.txt",
    header=None
)[0]

# Assign feature names
X_train.columns = feature_names
X_test.columns = feature_names

# Save processed datasets
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False, header=["Activity"])
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False, header=["Activity"])

print("Preprocessing completed successfully!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Processed files saved in:", OUTPUT_DIR)
