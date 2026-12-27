
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

# Load training and testing data
X_train = load_npz("data/processed/X_train.npz")
X_test = load_npz("data/processed/X_test.npz")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Model 1: Multinomial Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

# Model 2: Logistic Regression
lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)
lr_model.fit(X_train, y_train)

# Save trained models
joblib.dump(nb_model, "models/naive_bayes.pkl")
joblib.dump(lr_model, "models/logistic_regression.pkl")

print("MODEL TRAINING COMPLETED")
print("Naive Bayes: Trained successfully")
print("Logistic Regression: Trained successfully")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
