
from pathlib import Path
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load processed data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv")["Activity"]
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["Activity"]

# Scale features for Logistic Regression and SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "SVM": SVC(kernel="rbf")
}

results = []
best_f1 = -1
best_model = None
best_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...")

    if name in ["Logistic Regression", "SVM"]:
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted")
    recall = recall_score(y_test, predictions, average="weighted")
    f1 = f1_score(y_test, predictions, average="weighted")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Score: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name

# Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

# Save best model and scaler
joblib.dump(best_model, MODEL_DIR / "best_activity_model.joblib")
joblib.dump(scaler, MODEL_DIR / "activity_scaler.joblib")

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_name)
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, best_model.predict(
    X_test_scaled if best_name in ["Logistic Regression", "SVM"] else X_test
)))

print("\nTraining completed successfully!")
