
import pandas as pd

df = pd.read_csv("data/processed/train.csv")

# Select only the two confusing categories
focus = df[
    df["cyberbullying_type"].isin([
        "not_cyberbullying",
        "other_cyberbullying"
    ])
].copy()

# Select 100 reproducible random samples from each class
samples = []

for label in ["not_cyberbullying", "other_cyberbullying"]:
    subset = focus[focus["cyberbullying_type"] == label]

    sample = subset.sample(
        n=min(100, len(subset)),
        random_state=42
    )

    samples.append(sample)

audit = pd.concat(samples, ignore_index=True)

# Add blank human review columns
audit["human_review_label"] = ""
audit["review_notes"] = ""

# Save separately. Do not overwrite training data.
output = (
    "models/distilbert/results/"
    "training_label_audit.csv"
)

audit.to_csv(output, index=False, encoding="utf-8-sig")

print("Training audit file created successfully!")
print("Total samples:", len(audit))
print("Saved to:", output)
print("\nClass distribution:")
print(audit["cyberbullying_type"].value_counts())
