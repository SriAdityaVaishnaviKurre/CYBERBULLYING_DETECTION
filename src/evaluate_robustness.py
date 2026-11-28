import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "distilbert"
DATA_FILE = ROOT / "data" / "robustness" / "labeled_benchmark.csv"
OUTPUT_DIR = ROOT / "results" / "robustness"

MAX_LENGTH = 128
BATCH_SIZE = 8

LABELS = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Benchmark not found: {DATA_FILE}")

    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(f"Local model not found: {MODEL_DIR}")

    print("Loading benchmark...")
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    required_columns = {"id", "text", "expected_label", "test_type"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing CSV columns: {sorted(missing_columns)}")

    if data.empty or data["text"].isna().any():
        raise ValueError("Benchmark is empty or contains missing text.")

    invalid_labels = sorted(set(data["expected_label"]) - set(LABELS))
    if invalid_labels:
        raise ValueError(f"Unknown expected labels: {invalid_labels}")

    print("Loading local DistilBERT model...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

    mapping_path = MODEL_DIR / "label_mapping.json"
    with open(mapping_path, "r", encoding="utf-8") as file:
        label_mapping = json.load(file)

    device = torch.device("cpu")
    model.to(device)
    model.eval()

    predictions = []
    top_scores = []

    print(f"Evaluating {len(data)} messages...")

    for start in range(0, len(data), BATCH_SIZE):
        batch_texts = data["text"].iloc[start:start + BATCH_SIZE].tolist()

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            scores = torch.softmax(outputs.logits, dim=1)

        for row in scores:
            index = int(torch.argmax(row).item())
            predictions.append(label_mapping[str(index)])
            top_scores.append(round(float(row[index].item()) * 100, 2))

    results = data.copy()
    results["predicted_label"] = predictions
    results["top_model_score_percent"] = top_scores
    results["correct"] = (
        results["expected_label"] == results["predicted_label"]
    )

    accuracy = accuracy_score(
        results["expected_label"], results["predicted_label"]
    )
    macro_f1 = f1_score(
        results["expected_label"],
        results["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        results["expected_label"],
        results["predicted_label"],
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        results["expected_label"],
        results["predicted_label"],
        labels=LABELS,
    )

    results.to_csv(
        OUTPUT_DIR / "robustness_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv",
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv", encoding="utf-8-sig")

    type_summary = (
        results.groupby("test_type")
        .agg(
            samples=("id", "count"),
            correct=("correct", "sum"),
            accuracy_percent=("correct", "mean"),
        )
        .reset_index()
    )
    type_summary["accuracy_percent"] *= 100
    type_summary.to_csv(
        OUTPUT_DIR / "test_type_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics = {
        "evaluation": "Synthetic manually labeled robustness benchmark",
        "model": "Local DistilBERT",
        "samples": int(len(results)),
        "accuracy_percent": round(float(accuracy) * 100, 2),
        "macro_f1_percent": round(float(macro_f1) * 100, 2),
        "correct_predictions": int(results["correct"].sum()),
        "incorrect_predictions": int((~results["correct"]).sum()),
        "average_top_model_score_percent": round(
            float(results["top_model_score_percent"].mean()), 2
        ),
        "note": (
            "Small synthetic challenge set with manually assigned labels. "
            "Not a measure of real-world performance or a replacement "
            "for the original held-out test evaluation."
        ),
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Robustness Benchmark — Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Expected label")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=35, ha="right")
    ax.set_yticklabels(LABELS)

    for row in range(len(LABELS)):
        for col in range(len(LABELS)):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    print("\nROBUSTNESS EVALUATION COMPLETE")
    print("--------------------------------")
    print(f"Samples: {len(results)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1 * 100:.2f}%")
    print(f"Correct: {int(results['correct'].sum())}")
    print(f"Incorrect: {int((~results['correct']).sum())}")
    print(f"\nResults saved in: {OUTPUT_DIR}")

    print("\nPredictions by category:")
    print(
        results.groupby("expected_label")["correct"]
        .agg(["count", "sum"])
        .rename(columns={"count": "samples", "sum": "correct"})
    )


if __name__ == "__main__":
    main()
