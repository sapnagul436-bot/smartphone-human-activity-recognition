
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

ACTIVITY_NAMES = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_models():
    scaler = joblib.load(MODEL_DIR / "activity_scaler.joblib")
    model = joblib.load(MODEL_DIR / "best_activity_model.joblib")
    return scaler, model


@st.cache_data
def load_data():
    report = pd.read_csv(
        OUTPUT_DIR / "classification_report.csv",
        index_col=0
    )

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["Activity"]

    return report, X_test, y_test


scaler, model = load_models()
report, X_test, y_test = load_data()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏃 Activity Recognition")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Model Performance", "Activity Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Internship | Task 04")

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("📱 Smartphone Human Activity Recognition")

    st.markdown(
        "An intelligent machine learning system that identifies "
        "human physical activities using smartphone sensor data."
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    accuracy = report.loc["accuracy", "precision"] * 100
    f1_score = report.loc["weighted avg", "f1-score"] * 100

    col1.metric("Model Accuracy", f"{accuracy:.2f}%")
    col2.metric("Weighted F1-Score", f"{f1_score:.2f}%")
    col3.metric("Training Samples", "7,352")
    col4.metric("Test Samples", "2,947")

    st.markdown("### Project Information")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            """
            **Dataset Details**

            - Dataset: UCI HAR Dataset
            - Total records: 10,299
            - Features: 561
            - Activity classes: 6
            - Data source: Smartphone sensors
            """
        )

    with col2:
        st.success(
            """
            **Best Model**

            - Algorithm: Logistic Regression
            - Accuracy: 95.45%
            - Weighted F1-Score: 95.44%
            - Input: 561 extracted features
            """
        )

    st.markdown("### Recognized Activities")

    activity_cols = st.columns(3)

    for index, (activity_id, activity_name) in enumerate(
        ACTIVITY_NAMES.items()
    ):
        activity_cols[index % 3].markdown(
            f"**{activity_id}. {activity_name}**"
        )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance Analysis")

    st.markdown(
        "Evaluation results on the independent test dataset."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Precision",
        f"{report.loc['weighted avg', 'precision'] * 100:.2f}%"
    )

    col2.metric(
        "Recall",
        f"{report.loc['weighted avg', 'recall'] * 100:.2f}%"
    )

    col3.metric(
        "F1-Score",
        f"{report.loc['weighted avg', 'f1-score'] * 100:.2f}%"
    )

    st.markdown("### Activity-wise Classification Report")

    activity_report = report.loc[
        ["1", "2", "3", "4", "5", "6"],
        ["precision", "recall", "f1-score"]
    ].copy()

    activity_report.index = [
        ACTIVITY_NAMES[int(i)] for i in activity_report.index
    ]

    st.dataframe(
        (activity_report * 100).round(2),
        width="stretch"
    )

    st.markdown("### Activity-wise F1-Score")

    st.bar_chart(activity_report["f1-score"] * 100)

    st.markdown("### Confusion Matrix")

    confusion_path = OUTPUT_DIR / "confusion_matrix.png"

    if confusion_path.exists():
        st.image(
            str(confusion_path),
            caption="Human Activity Recognition Confusion Matrix",
            width="stretch"
        )
    else:
        st.warning("Confusion matrix image not found.")

# --------------------------------------------------
# ACTIVITY PREDICTION
# --------------------------------------------------

elif page == "Activity Prediction":

    st.title("🤖 Activity Prediction")

    st.markdown(
        "Select a sample from the test dataset to see the "
        "model's predicted physical activity."
    )

    sample_index = st.number_input(
        "Test sample number",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0,
        step=1
    )

    if st.button("Predict Activity", type="primary"):

        sample = X_test.iloc[[int(sample_index)]]

        scaled_sample = scaler.transform(sample)

        prediction = model.predict(scaled_sample)[0]

        actual = y_test.iloc[int(sample_index)]

        predicted_name = ACTIVITY_NAMES[int(prediction)]
        actual_name = ACTIVITY_NAMES[int(actual)]

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.success(
                f"### Predicted Activity\n{predicted_name}"
            )

        with col2:
            st.info(
                f"### Actual Activity\n{actual_name}"
            )

        if prediction == actual:
            st.success("Correct prediction!")
        else:
            st.warning(
                "The prediction does not match the actual activity."
            )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(scaled_sample)[0]

            probability_df = pd.DataFrame({
                "Activity": [
                    ACTIVITY_NAMES[int(c)] for c in model.classes_
                ],
                "Probability": probabilities * 100
            })

            st.markdown("### Prediction Probabilities")

            st.bar_chart(
                probability_df.set_index("Activity")
            )

    st.caption(
        "Note: This demonstration uses preprocessed test samples. "
        "It does not collect live smartphone sensor readings."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Human Activity Recognition | Logistic Regression | "
    "UCI HAR Dataset"
)
