from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from loadData import save_iris_data_to_files, split_iris_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def build_models():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=200),
    }


def train_and_save_models():
    MODELS_DIR.mkdir(exist_ok=True)

    save_iris_data_to_files(test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test, feature_names, target_names = split_iris_data(
        test_size=0.2,
        random_state=42,
    )

    results = {}
    print("\n===== Training models =====")

    for model_name, model in build_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        model_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(model, model_path)

        results[model_name] = {
            "model": model,
            "accuracy": accuracy,
            "path": model_path,
        }

        print(f"{model_name}: accuracy={accuracy:.4f}, saved={model_path}")

    best_model_name = max(results, key=lambda name: results[name]["accuracy"])
    best_model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(results[best_model_name]["model"], best_model_path)

    print("\n===== Best model =====")
    print(f"Best model: {best_model_name}")
    print(f"Best accuracy: {results[best_model_name]['accuracy']:.4f}")
    print(f"Saved best model: {best_model_path}")

    return results, best_model_name, feature_names, target_names


def main():
    train_and_save_models()


if __name__ == "__main__":
    main()
