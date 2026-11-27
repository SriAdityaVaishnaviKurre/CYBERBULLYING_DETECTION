
import pandas as pd

DATA_PATH = "data/raw/cyberbullying_tweets.csv"

def main():
    df = pd.read_csv(DATA_PATH)

    # Group identical tweet texts and count distinct labels
    grouped = (
        df.groupby("tweet_text")["cyberbullying_type"]
        .agg(["count", "nunique"])
        .reset_index()
    )

    repeated = grouped[grouped["count"] > 1]

    conflicting = grouped[grouped["nunique"] > 1]

    same_label = grouped[
        (grouped["count"] > 1) &
        (grouped["nunique"] == 1)
    ]

    print("=" * 55)
    print("DUPLICATE AND LABEL CONFLICT ANALYSIS")
    print("=" * 55)

    print("\nTotal dataset rows:", len(df))
    print("Unique tweet texts:", df["tweet_text"].nunique())
    print("Repeated tweet texts:", len(repeated))
    print("Repeated texts with same label:", len(same_label))
    print("Repeated texts with conflicting labels:", len(conflicting))

    print("\nNumber of rows involved in label conflicts:")
    if not conflicting.empty:
        conflict_texts = set(conflicting["tweet_text"])
        print(df[df["tweet_text"].isin(conflict_texts)].shape[0])
    else:
        print(0)

    print("\nExamples of conflicting labels:")

    for tweet in conflicting["tweet_text"].head(5):
        print("\nTweet:", tweet[:200])

        labels = df.loc[
            df["tweet_text"] == tweet,
            "cyberbullying_type"
        ].value_counts()

        print(labels.to_dict())

    print("\n" + "=" * 55)
    print("ANALYSIS COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
