
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words because they affect sentiment.
NEGATION_WORDS = {"not", "no", "never", "nor", "neither"}

STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


def clean_text(text):
    """
    Clean and normalize customer review text.
    """

    if not isinstance(text, str):
        return ""

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    tokens = text.split()

    # Remove stop words
    tokens = [
        word for word in tokens
        if word not in STOP_WORDS
    ]

    # Reconstruct cleaned text
    return " ".join(tokens)



import pandas as pd

if __name__ == "__main__":

    # Load cleaned dataset
    df = pd.read_csv("data/processed/cleaned_reviews.csv")

    print("Original Dataset Shape:", df.shape)

    # Apply text preprocessing
    df["cleaned_text"] = df["review_text"].apply(clean_text)

    # Remove reviews that become empty after preprocessing
    df = df[df["cleaned_text"].str.strip() != ""]

    # Save preprocessed dataset
    df.to_csv(
        "data/processed/preprocessed_reviews.csv",
        index=False
    )

    print("\nPreprocessing completed!")
    print("Final Dataset Shape:", df.shape)

    print("\nOriginal Review:")
    print(df["review_text"].iloc[0])

    print("\nProcessed Review:")
    print(df["cleaned_text"].iloc[0])

    print("\nSaved: data/processed/preprocessed_reviews.csv")

