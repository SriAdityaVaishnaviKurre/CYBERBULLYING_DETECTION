
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/processed/cleaned_cyberbullying.csv")
OUTPUT_DIR = Path("data/processed")

TEST_SIZE = 0.20
RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("TRAIN / TEST DATA SPLITTING")
    print("=" * 60)

    # Load cleaned dataset
    df = pd.read_csv(INPUT_PATH)

    # Separate input text and target labels
    X = df["tweet_text"]
    y = df["cyberbullying_type"]

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Reconstruct datasets
    train_df = pd.DataFrame({
        "tweet_text": X_train,
        "cyberbullying_type": y_train
    })

    test_df = pd.DataFrame({
        "tweet_text": X_test,
        "cyberbullying_type": y_test
    })

    # Check for text overlap
    overlap = set(train_df["tweet_text"]) & set(test_df["tweet_text"])

    # Save datasets
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nDataset sizes:")
    print("Total:", len(df))
    print("Training:", len(train_df))
    print("Testing:", len(test_df))

    print("\nTraining label distribution:")
    print(train_df["cyberbullying_type"].value_counts())

    print("\nTesting label distribution:")
    print(test_df["cyberbullying_type"].value_counts())

    print("\nLeakage check:")
    print("Overlapping tweet texts:", len(overlap))

    print("\nSplit proportions:")
    print(f"Training: {len(train_df) / len(df) * 100:.2f}%")
    print(f"Testing: {len(test_df) / len(df) * 100:.2f}%")

    if len(overlap) != 0:
        raise ValueError("Data leakage detected!")

    print("\nTraining and testing datasets saved successfully.")
    print("DATA SPLITTING COMPLETED")


if __name__ == "__main__":
    main()
