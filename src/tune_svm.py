
import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

TRAIN_PATH = Path("data/processed/train.csv")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

RANDOM_STATE = 42


def create_pipeline(C=1.0, class_weight=None):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=2,
                max_features=100000,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LinearSVC(
                C=C,
                class_weight=class_weight,
                random_state=RANDOM_STATE,
                max_iter=5000
            )
        )
    ])


def main():

    print("=" * 60)
    print("LINEAR SVM VALIDATION EXPERIMENT")
    print("=" * 60)

    df = pd.read_csv(TRAIN_PATH)

    X = df["tweet_text"]
    y = df["cyberbullying_type"]

    # Internal split: test dataset remains untouched
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nInternal training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    configurations = [
        {"name": "SVM_standard_C1", "C": 1.0, "class_weight": None},
        {"name": "SVM_balanced_C1", "C": 1.0, "class_weight": "balanced"},
        {"name": "SVM_balanced_C2", "C": 2.0, "class_weight": "balanced"}
    ]

    results = []
    best_score = -1
    best_model = None
    best_name = None

    for config in configurations:

        name = config["name"]

        print("\n" + "-" * 60)
        print("Experiment:", name)

        model = create_pipeline(
            C=config["C"],
            class_weight=config["class_weight"]
        )

        start = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        macro_precision = precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )

        macro_recall = recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro Precision: {macro_precision:.4f}")
        print(f"Macro Recall: {macro_recall:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Training time: {training_time:.2f} seconds")

        print("\nValidation classification report:")
        print(
            classification_report(
                y_val,
                predictions,
                zero_division=0
            )
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro_Precision": macro_precision,
            "Macro_Recall": macro_recall,
            "Macro_F1": macro_f1,
            "Training_Time_Seconds": training_time
        })

        if macro_f1 > best_score:
            best_score = macro_f1
            best_model = model
            best_name = name

    # Save validation comparison
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "Macro_F1",
        ascending=False
    )

    results_df.to_csv(
        RESULT_DIR / "svm_validation_comparison.csv",
        index=False
    )

    # Retrain selected configuration on the complete training set
    print("\n" + "=" * 60)
    print("BEST VALIDATION CONFIGURATION:", best_name)
    print("Validation Macro F1:", round(best_score, 4))
    print("=" * 60)

    best_model.fit(X, y)

    joblib.dump(
        best_model,
        MODEL_DIR / "best_svm.joblib"
    )

    print("\nSaved selected model: models/best_svm.joblib")
    print("Saved validation results: results/svm_validation_comparison.csv")
    print("\nSVM VALIDATION EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
