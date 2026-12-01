
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load test data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["Activity"]

# Load the saved scaler and best model
scaler = joblib.load(MODEL_DIR / "activity_scaler.joblib")
model = joblib.load(MODEL_DIR / "best_activity_model.joblib")

# Apply the same scaling used during training
X_test_scaled = scaler.transform(X_test)

# Generate predictions
predictions = model.predict(X_test_scaled)

# Save classification report
report = classification_report(
    y_test,
    predictions,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

# Generate confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Walking", "Upstairs", "Downstairs",
                 "Sitting", "Standing", "Laying"],
    yticklabels=["Walking", "Upstairs", "Downstairs",
                 "Sitting", "Standing", "Laying"]
)

plt.title("Human Activity Recognition - Confusion Matrix")
plt.xlabel("Predicted Activity")
plt.ylabel("Actual Activity")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
plt.close()

print("Evaluation completed successfully!")
print("Confusion matrix saved.")
print("Classification report saved.")
