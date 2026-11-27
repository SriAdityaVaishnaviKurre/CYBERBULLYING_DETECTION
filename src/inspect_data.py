
import pandas as pd
import re
from pathlib import Path

DATA_PATH = Path("data/raw/cyberbullying_tweets.csv")

def main():
    df = pd.read_csv(DATA_PATH)

    print("=" * 55)
    print("CYBERBULLYING DATASET QUALITY REPORT")
    print("=" * 55)

    print("\n1. Dataset dimensions:")
    print(df.shape)

    print("\n2. Duplicate complete rows:")
    print(df.duplicated().sum())

    print("\n3. Duplicate tweet texts:")
    print(df["tweet_text"].duplicated().sum())

    print("\n4. Empty or whitespace-only tweets:")
    empty_count = df["tweet_text"].astype(str).str.strip().eq("").sum()
    print(empty_count)

    print("\n5. Text length statistics:")
    lengths = df["tweet_text"].astype(str).str.len()
    print(lengths.describe())

    print("\n6. Label distribution:")
    print(df["cyberbullying_type"].value_counts())

    print("\n7. Label percentages:")
    print(
        df["cyberbullying_type"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n8. Sample tweets from each category:")
    for label in sorted(df["cyberbullying_type"].unique()):
        sample = df.loc[
            df["cyberbullying_type"] == label,
            "tweet_text"
        ].iloc[0]

        print(f"\n[{label}]")
        print(sample[:250])

    print("\n" + "=" * 55)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
