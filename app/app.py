from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"

MODEL_OPTIONS = {
    "KNN": "KNN.pkl",
    "Decision Tree": "DecisionTree.pkl",
    "Logistic Regression": "LogisticRegression.pkl",
}

MODEL_COMPARISON_PATH = DOCS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_PATH = DOCS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = DOCS_DIR / "confusion_matrix.png"
MODEL_ANALYSIS_PATH = DOCS_DIR / "model_analysis.md"


@st.cache_resource
def load_selected_model(file_name):
    model_path = MODELS_DIR / file_name
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    return joblib.load(model_path)


@st.cache_data
def load_iris_dataframe():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["species"] = df["target"].map(lambda index: iris.target_names[index])
    return iris, df


def show_evaluation_results():
    st.subheader("Model Metrics")
    if MODEL_COMPARISON_PATH.exists():
        metrics_df = pd.read_csv(MODEL_COMPARISON_PATH)
        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.warning("docs/model_comparison.csv not found. Please run `python src/evaluate.py`.")

    st.subheader("Classification Report")
    if CLASSIFICATION_REPORT_PATH.exists():
        st.text(CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))
    else:
        st.warning("docs/classification_report.txt not found. Please run `python src/evaluate.py`.")

    st.subheader("Confusion Matrix")
    if CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix", use_container_width=True)
    else:
        st.warning("docs/confusion_matrix.png not found. Please run `python src/evaluate.py`.")

    if MODEL_ANALYSIS_PATH.exists():
        st.subheader("Evaluation Notes")
        st.markdown(MODEL_ANALYSIS_PATH.read_text(encoding="utf-8"))


st.set_page_config(
    page_title="Iris Classification System",
    page_icon="IR",
    layout="wide",
)

st.title("Iris Classification System")

iris, df = load_iris_dataframe()

with st.sidebar:
    st.header("Dataset")
    st.write(
        "The Iris dataset contains 150 flower samples from three species: "
        "setosa, versicolor, and virginica. Each sample has four measurements "
        "in centimeters."
    )

    selected_model_name = st.selectbox(
        "Model",
        list(MODEL_OPTIONS.keys()),
        index=0,
    )

    st.header("Input Features")
    sepal_length = st.slider("sepal length (cm)", 4.0, 8.0, 5.1, 0.1)
    sepal_width = st.slider("sepal width (cm)", 2.0, 4.5, 3.5, 0.1)
    petal_length = st.slider("petal length (cm)", 1.0, 7.0, 1.4, 0.1)
    petal_width = st.slider("petal width (cm)", 0.1, 2.5, 0.2, 0.1)
    predict_button = st.button("Predict", type="primary")


tab_predict, tab_data, tab_evaluation, tab_report = st.tabs(
    ["Prediction", "Dataset", "Model Evaluation", "Project Report"]
)

sample = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=iris.feature_names,
)

with tab_predict:
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("Input Sample")
        input_table = pd.DataFrame(
            {
                "Feature": iris.feature_names,
                "Value": sample.iloc[0].values,
            }
        )
        st.table(input_table)

    with right_col:
        st.subheader("Prediction Result")
        st.caption(f"Selected model: {selected_model_name}")

        if predict_button:
            try:
                model = load_selected_model(MODEL_OPTIONS[selected_model_name])
                prediction = int(model.predict(sample)[0])
                predicted_name = iris.target_names[prediction]

                st.success(f"Predicted class: {predicted_name}")

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(sample)[0]
                    confidence = float(np.max(probabilities))
                    st.metric("Confidence", f"{confidence:.2%}")

                    probability_df = pd.DataFrame(
                        {
                            "Class": iris.target_names,
                            "Probability": probabilities,
                        }
                    )
                    st.bar_chart(probability_df.set_index("Class"))
                else:
                    st.info("This model does not provide probability output.")
            except FileNotFoundError as error:
                st.error(
                    f"Model file not found: {error.filename}. "
                    "Please run `python src/train.py` first."
                )
            except Exception as error:
                st.error(f"Prediction failed: {error}")
        else:
            st.info("Set the four feature values in the sidebar, then click Predict.")

with tab_data:
    st.subheader("Iris Dataset Overview")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Samples", df.shape[0])
    metric_cols[1].metric("Features", 4)
    metric_cols[2].metric("Classes", 3)

    feature_info = pd.DataFrame(
        {
            "Feature": iris.feature_names,
            "Meaning": [
                "sepal length",
                "sepal width",
                "petal length",
                "petal width",
            ],
            "Unit": ["cm", "cm", "cm", "cm"],
        }
    )
    st.dataframe(feature_info, use_container_width=True)

    st.subheader("Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Class Distribution")
    st.bar_chart(df["species"].value_counts())

with tab_evaluation:
    show_evaluation_results()

with tab_report:
    report_path = DOCS_DIR / "project_report.md"
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.warning("docs/project_report.md not found.")
