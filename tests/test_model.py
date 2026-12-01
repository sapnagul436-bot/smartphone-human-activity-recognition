
from pathlib import Path
import unittest
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


class TestActivityRecognition(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(
            MODEL_DIR / "best_activity_model.joblib"
        )

        cls.scaler = joblib.load(
            MODEL_DIR / "activity_scaler.joblib"
        )

        cls.X_test = pd.read_csv(DATA_DIR / "X_test.csv")
        cls.y_test = pd.read_csv(
            DATA_DIR / "y_test.csv"
        )["Activity"]

        cls.X_test_scaled = cls.scaler.transform(cls.X_test)
        cls.predictions = cls.model.predict(cls.X_test_scaled)

    def test_model_loaded(self):
        self.assertIsNotNone(self.model)

    def test_feature_count(self):
        self.assertEqual(self.X_test.shape[1], 561)

    def test_no_missing_values(self):
        self.assertFalse(self.X_test.isnull().values.any())

    def test_prediction_count(self):
        self.assertEqual(
            len(self.predictions),
            len(self.y_test)
        )

    def test_valid_activity_labels(self):
        valid_labels = {1, 2, 3, 4, 5, 6}
        self.assertTrue(
            set(self.predictions).issubset(valid_labels)
        )

    def test_model_accuracy(self):
        accuracy = accuracy_score(
            self.y_test,
            self.predictions
        )

        print(f"\nTest Accuracy: {accuracy:.4f}")

        self.assertGreaterEqual(accuracy, 0.90)


if __name__ == "__main__":
    unittest.main()
