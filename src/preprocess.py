
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/cyberbullying_tweets.csv")
OUTPUT_PATH = Path("data/processed/cleaned_cyberbullying.csv")


def main():
    print("=" * 60)
    print("CYBERBULLYING DATA PREPROCESSING")
    print("=" * 60)

    # 1. Load original dataset
    df = pd.read_csv(RAW_PATH)

    original_count = len(df)

    print(f"\nOriginal records: {original_count}")

    # 2. Remove missing and empty records
    df = df.dropna(subset=["tweet_text", "cyberbullying_type"])

    df["tweet_text"] = df["tweet_text"].astype(str).str.strip()

    df = df[df["tweet_text"] != ""]

    # 3. Identify texts having conflicting labels
    label_counts = (
        df.groupby("tweet_text")["cyberbullying_type"]
        .nunique()
    )

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    conflicting_rows = df[
        df["tweet_text"].isin(conflicting_texts)
    ]

    print(
        "Conflicting unique tweet texts:",
        len(conflicting_texts)
    )

    print(
        "Records removed due to label conflicts:",
        len(conflicting_rows)
    )

    # 4. Remove all conflicting tweet texts
    df = df[
        ~df["tweet_text"].isin(conflicting_texts)
    ].copy()

    # 5. Remove exact duplicate tweet texts
    before_deduplication = len(df)

    df = df.drop_duplicates(
        subset=["tweet_text"],
        keep="first"
    ).reset_index(drop=True)

    duplicates_removed = before_deduplication - len(df)

    # 6. Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    # 7. Print cleaning report
    print("\nCLEANING REPORT")
    print("-" * 40)

    print("Original records:", original_count)
    print("Conflicting records removed:", len(conflicting_rows))
    print("Duplicate records removed:", duplicates_removed)
    print("Final cleaned records:", len(df))

    print("\nFinal label distribution:")
    print(df["cyberbullying_type"].value_counts())

    print("\nFinal dataset shape:", df.shape)

    print("\nSaved cleaned dataset to:")
    print(OUTPUT_PATH)

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
