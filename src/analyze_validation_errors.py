
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert"
LABEL_FILE = MODEL_DIR / "label_mapping.json"

OUTPUT_DIR = MODEL_DIR / "results" / "validation_analysis"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.15
MAX_LENGTH = 128
BATCH_SIZE = 16

DEVICE = torch.device("cpu")


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("DISTILBERT VALIDATION ERROR ANALYSIS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load training dataset
    print("\n[1/6] Loading training dataset...")

    df = pd.read_csv(TRAIN_FILE)

    required_columns = {"tweet_text", "cyberbullying_type"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns: {required_columns}"
        )

    df = df.dropna(
        subset=["tweet_text", "cyberbullying_type"]
    ).copy()

    df["tweet_text"] = df["tweet_text"].astype(str)

    X = df["tweet_text"]
    y = df["cyberbullying_type"]

    print("Training dataset rows:", len(df))

    # 2. Recreate the original validation split
    print("\n[2/6] Recreating validation split...")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    if len(X_val) != 5326:
        raise ValueError(
            "Validation split size differs from the expected "
            "5,326 samples. Check the original split settings."
        )

    # 3. Load label mapping
    print("\n[3/6] Loading label mapping...")

    with open(LABEL_FILE, "r", encoding="utf-8") as file:
        label_mapping = json.load(file)

    class_ids = sorted(
        label_mapping.keys(),
        key=lambda item: int(item)
    )

    class_names = [
        label_mapping[class_id]
        for class_id in class_ids
    ]

    label_to_id = {
        label_mapping[class_id]: int(class_id)
        for class_id in class_ids
    }

    # 4. Load trained model
    print("\n[4/6] Loading DistilBERT model...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    # 5. Generate validation predictions
    print("\n[5/6] Generating validation predictions...")

    texts = X_val.tolist()
    predictions = []
    confidence_scores = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch_texts = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

        batch_predictions = torch.argmax(
            probabilities,
            dim=1
        ).tolist()

        batch_confidence = torch.max(
            probabilities,
            dim=1
        ).values.tolist()

        predictions.extend(batch_predictions)
        confidence_scores.extend(batch_confidence)

        completed = min(start + BATCH_SIZE, len(texts))

        print(
            f"\rProcessed {completed}/{len(texts)} samples",
            end=""
        )

    print("\n")

    predicted_labels = [
        label_mapping[str(index)]
        for index in predictions
    ]

    true_labels = y_val.tolist()

    # 6. Calculate metrics
    print("[6/6] Calculating validation metrics...")

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=class_names,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=class_names
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    # Save all validation predictions
    results_df = pd.DataFrame({
        "tweet_text": texts,
        "actual_label": true_labels,
        "predicted_label": predicted_labels,
        "confidence": confidence_scores
    })

    results_df["confidence"] = (
        results_df["confidence"] * 100
    ).round(2)

    results_df.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    # Save incorrectly classified examples
    errors_df = results_df[
        results_df["actual_label"]
        != results_df["predicted_label"]
    ].copy()

    errors_df.to_csv(
        OUTPUT_DIR / "validation_errors.csv",
        index=False
    )

    # Save confusion matrix and classification report
    matrix_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    # Focus specifically on the two difficult categories
    focus_classes = {
        "not_cyberbullying",
        "other_cyberbullying"
    }

    focused_errors = errors_df[
        errors_df["actual_label"].isin(focus_classes)
        & errors_df["predicted_label"].isin(focus_classes)
    ].copy()

    focused_errors.to_csv(
        OUTPUT_DIR / "not_vs_other_confusions.csv",
        index=False
    )

    # Save summary metrics
    metrics = {
        "validation_samples": len(X_val),
        "validation_accuracy": round(float(accuracy), 4),
        "validation_macro_f1": round(float(macro_f1), 4),
        "incorrect_predictions": len(errors_df),
        "not_vs_other_confusions": len(focused_errors),
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "max_length": MAX_LENGTH
    }

    with open(
        OUTPUT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Display results
    print("\n" + "=" * 65)
    print("VALIDATION RESULTS")
    print("=" * 65)

    print(f"Validation Accuracy: {accuracy * 100:.2f}%")
    print(f"Validation Macro F1: {macro_f1 * 100:.2f}%")
    print("Validation Samples:", len(X_val))
    print("Incorrect Predictions:", len(errors_df))

    print("\nCLASSIFICATION REPORT")
    print(
        report_df.round(4).to_string()
    )

    print("\nCONFUSION MATRIX")
    print(matrix_df)

    print("\nNOT CYBERBULLYING vs OTHER CYBERBULLYING")
    print("Confused examples:", len(focused_errors))

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    print("\nVALIDATION ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
