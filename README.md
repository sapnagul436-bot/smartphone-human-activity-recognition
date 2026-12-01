
# Smartphone Human Activity Recognition

A machine learning project that recognizes six human physical activities using smartphone sensor data from the UCI HAR Dataset.

## Project Overview

This project uses machine learning to classify human activities based on 561 extracted features from smartphone accelerometer and gyroscope sensors.

## Activities Recognized

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

## Dataset

- Source: UCI Human Activity Recognition Using Smartphones
- Total samples: 10,299
- Features: 561
- Training samples: 7,352
- Testing samples: 2,947
- Classes: 6

## Machine Learning Models

Three algorithms were evaluated:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

**Best Model:** Logistic Regression

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 95.45% |
| Precision | 95.63% |
| Recall | 95.45% |
| Weighted F1-Score | 95.44% |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Structure

```text
Task_04_Smartphone_Human_Activity_Recognition/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── outputs/
├── reports/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## Run the Project

1. Activate the project environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch the dashboard:

```bash
python -m streamlit run app/app.py
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Important Note

The dashboard demonstrates predictions using preprocessed test samples. It does not currently perform live activity recognition from smartphone sensors.

## Acknowledgement

Dataset: UCI Machine Learning Repository — Human Activity Recognition Using Smartphones.
