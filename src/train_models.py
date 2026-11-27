
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

MODEL_DIR = Path("models")
RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

RANDOM_STATE = 42


def create_models():
    """Create independent TF-IDF and classifier pipelines."""

    models = {
        "Naive_Bayes": MultinomialNB(alpha=0.5),

        "Logistic_Regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE
        ),

        "Linear_SVM": LinearSVC(
            random_state=RANDOM_STATE,
            max_iter=5000
        )
    }

    pipelines = {}

    for name, classifier in models.items():

        pipelines[name] = Pipeline([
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
            ("classifier", classifier)
        ])

    return pipelines


def evaluate_model(name, model, X_test, y_test):

    start_time = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = time.perf_counter() - start_time

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(f"\n{name} classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save classification report
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / f"{name}_classification_report.csv"
    )

    # Save confusion matrix
    labels = sorted(y_test.unique())

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Inference_Time_Seconds": inference_time
    }


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CYBERBULLYING DETECTION - MODEL COMPARISON")
    print("=" * 65)

    # Load training and testing datasets
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df["tweet_text"]
    y_train = train_df["cyberbullying_type"]

    X_test = test_df["tweet_text"]
    y_test = test_df["cyberbullying_type"]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    pipelines = create_models()

    results = []

    for name, model in pipelines.items():

        print("\n" + "=" * 65)
        print("TRAINING:", name)
        print("=" * 65)

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        print(f"Training time: {training_time:.2f} seconds")

        # Save trained pipeline
        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)

        print("Model saved:", model_path)

        # Evaluate on the same untouched test set
        metrics = evaluate_model(
            name,
            model,
            X_test,
            y_test
        )

        metrics["Training_Time_Seconds"] = training_time

        results.append(metrics)

    # Create comparison table
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Macro_F1",
        ascending=False
    )

    results_path = RESULT_DIR / "model_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nBest model by Macro F1:")
    print(results_df.iloc[0]["Model"])

    # Create model comparison graph
    metrics_to_plot = [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1",
        "Weighted_F1"
    ]

    results_plot = results_df.set_index("Model")[metrics_to_plot]

    results_plot.plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.title("Machine Learning Model Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nComparison CSV saved:", results_path)
    print("Performance graph saved.")
    print("\nALL MODELS TRAINED AND EVALUATED SUCCESSFULLY")


if __name__ == "__main__":
    main()

