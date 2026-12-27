
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, f1_score

# Load training and testing data
X_train = load_npz("data/processed/X_train.npz")
X_test = load_npz("data/processed/X_test.npz")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Define model
model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

# Hyperparameter search
param_grid = {
    "C": [0.1, 0.5, 1, 2, 5],
    "class_weight": [
        "balanced",
        {
            "Negative": 5,
            "Neutral": 3,
            "Positive": 1
        },
        {
            "Negative": 7,
            "Neutral": 4,
            "Positive": 1
        }
    ]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    model,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# Train and optimize
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# Evaluate optimized model
predictions = best_model.predict(X_test)

print("\nBEST PARAMETERS:")
print(grid_search.best_params_)

print("\nBEST CROSS-VALIDATION MACRO F1:")
print(round(grid_search.best_score_, 4))

print("\nOPTIMIZED MODEL TEST RESULTS:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("Test Macro F1:", round(
    f1_score(y_test, predictions, average="macro"), 4
))

# Save optimized model
joblib.dump(best_model, "models/best_sentiment_model.pkl")

print("\nOptimized model saved successfully!")
