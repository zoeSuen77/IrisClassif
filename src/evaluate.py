from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from loadData import split_iris_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"


MODEL_FILES = {
    "KNN": "KNN.pkl",
    "Decision Tree": "DecisionTree.pkl",
    "Logistic Regression": "LogisticRegression.pkl",
}


def load_models():
    models = {}
    missing_files = []

    for model_name, file_name in MODEL_FILES.items():
        model_path = MODELS_DIR / file_name
        if model_path.exists():
            models[model_name] = joblib.load(model_path)
        else:
            missing_files.append(str(model_path))

    if missing_files:
        missing_text = "\n".join(missing_files)
        raise FileNotFoundError(
            "Missing model files. Please run `python src/train.py` first:\n"
            f"{missing_text}"
        )

    return models


def calculate_weighted_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)

    return {
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
        "Recall": round(recall_score(y_test, y_pred, average="weighted"), 4),
        "F1-score": round(f1_score(y_test, y_pred, average="weighted"), 4),
    }


def evaluate_models(models, X_test, y_test):
    rows = []

    for model_name, model in models.items():
        metrics = calculate_weighted_metrics(model, X_test, y_test)
        rows.append({"Model": model_name, **metrics})

    return pd.DataFrame(rows)


def save_best_model(models, comparison_df):
    best_model_name = comparison_df.sort_values(
        by=["Accuracy", "F1-score", "Precision", "Recall"],
        ascending=False,
    ).iloc[0]["Model"]

    best_model = models[best_model_name]
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")

    return best_model_name, best_model


def save_classification_report(best_model, X_test, y_test, target_names):
    y_pred = best_model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=target_names)
    report_path = DOCS_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def save_confusion_matrix(best_model, X_test, y_test, target_names):
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names,
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    matrix_path = DOCS_DIR / "confusion_matrix.png"
    plt.savefig(matrix_path, dpi=300, bbox_inches="tight")
    plt.close()

    return matrix_path, cm


def save_model_analysis(best_model_name, comparison_df, cm, target_names):
    best_row = comparison_df[comparison_df["Model"] == best_model_name].iloc[0]
    total = int(cm.sum())
    correct = int(cm.diagonal().sum())
    incorrect = total - correct

    class_lines = []
    for index, target_name in enumerate(target_names):
        class_total = int(cm[index].sum())
        class_correct = int(cm[index, index])
        class_lines.append(
            f"- {target_name}: {class_correct}/{class_total} samples classified correctly."
        )

    analysis = f"""# Model Evaluation Analysis

The Iris dataset was split with `test_size=0.2` and `random_state=42`, giving 120 training samples and 30 testing samples. The evaluation uses the held-out test set only, so the reported metrics do not reuse training data.

The selected best model is **{best_model_name}**. Its test metrics are Accuracy={best_row['Accuracy']:.4f}, Precision={best_row['Precision']:.4f}, Recall={best_row['Recall']:.4f}, and F1-score={best_row['F1-score']:.4f}. The confusion matrix contains {total} test samples, with {correct} correct predictions and {incorrect} errors.

## Per-class Result

{chr(10).join(class_lines)}

Because Iris is a small and clean teaching dataset, a perfect score on one fixed split should be interpreted carefully. Cross-validation or repeated splits would provide a stronger estimate of generalization.
"""

    analysis_path = DOCS_DIR / "model_analysis.md"
    analysis_path.write_text(analysis, encoding="utf-8")
    return analysis_path


def main():
    DOCS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    _, X_test, _, y_test, _, target_names = split_iris_data(
        test_size=0.2,
        random_state=42,
    )

    models = load_models()
    comparison_df = evaluate_models(models, X_test, y_test)
    comparison_path = DOCS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    best_model_name, best_model = save_best_model(models, comparison_df)
    report_path = save_classification_report(best_model, X_test, y_test, target_names)
    matrix_path, cm = save_confusion_matrix(best_model, X_test, y_test, target_names)
    analysis_path = save_model_analysis(best_model_name, comparison_df, cm, target_names)

    print("\n===== Model comparison =====")
    print(comparison_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Saved comparison: {comparison_path}")
    print(f"Saved classification report: {report_path}")
    print(f"Saved confusion matrix: {matrix_path}")
    print(f"Saved analysis: {analysis_path}")


if __name__ == "__main__":
    main()
