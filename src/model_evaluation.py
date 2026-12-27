
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Load test data
X_test = load_npz("data/processed/X_test.npz")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load trained models
models = {
    "Naive Bayes": joblib.load("models/naive_bayes.pkl"),
    "Logistic Regression": joblib.load("models/logistic_regression.pkl")
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 4),
        "Macro F1": round(macro_f1, 4)
    })

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["Negative", "Neutral", "Positive"]
    ))

print("\nMODEL COMPARISON")
print(pd.DataFrame(results))
