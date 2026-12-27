
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Load preprocessed dataset
df = pd.read_csv("data/processed/preprocessed_reviews.csv")

X = df["cleaned_text"]
y = df["sentiment"]

# Split data before fitting TF-IDF to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Convert text into numerical features
tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Save feature matrices
save_npz("data/processed/X_train.npz", X_train_tfidf)
save_npz("data/processed/X_test.npz", X_test_tfidf)

# Save target labels
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

# Save trained TF-IDF vectorizer
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

print("TF-IDF FEATURE ENGINEERING COMPLETED")
print("Training Features:", X_train_tfidf.shape)
print("Testing Features:", X_test_tfidf.shape)
print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)
print("Vocabulary Size:", len(tfidf.vocabulary_))
