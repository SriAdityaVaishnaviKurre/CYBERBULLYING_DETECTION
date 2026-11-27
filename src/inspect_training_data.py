
import pandas as pd

# Load only the training dataset
df = pd.read_csv("data/processed/train.csv")

print("Total training samples:", len(df))
print("\nClass distribution:")
print(df["cyberbullying_type"].value_counts())

# Focus on the two confusing categories
classes = ["not_cyberbullying", "other_cyberbullying"]

for category in classes:
    subset = df[df["cyberbullying_type"] == category]

    print(f"\n\n===== {category} =====")
    print("Total samples:", len(subset))

    print("\nRandom 15 examples:")
    for i, tweet in enumerate(
        subset["tweet_text"].sample(
            n=min(15, len(subset)),
            random_state=42
        ),
        start=1
    ):
        print(f"\n{i}. {tweet}")
