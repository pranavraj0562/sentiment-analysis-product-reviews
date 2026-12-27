# Sentiment Analysis for Product Reviews

## Project Overview
A Machine Learning and Natural Language Processing (NLP) project that analyzes Amazon customer product reviews and classifies them into three sentiment categories:
- Positive
- Negative
- Neutral

**Industry:** E-commerce

## Objectives
- Analyze customer opinions from product reviews.
- Clean and preprocess textual data.
- Convert text into numerical features using TF-IDF.
- Train and compare machine learning classification models.
- Evaluate model performance.
- Deploy an interactive sentiment prediction application.

## Technology Stack
- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Git and GitHub

## Dataset
**Dataset:** Amazon Consumer Reviews

**Selected file:** `1429_1.csv`

- Original records: 34,660
- Processed records: 34,626
- Features: 21 original columns

Sentiment mapping:
| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

The dataset is not included in this repository. Download it from Kaggle and place the selected CSV inside `data/raw/`.

## Project Workflow

### Phase 1: Setup and Data Collection
Configured Python environment, installed dependencies and collected the dataset.

### Phase 2: Exploratory Data Analysis
Analyzed missing values, duplicates, rating distribution, sentiment distribution and review lengths.

### Phase 3: NLP Preprocessing
Applied lowercasing, noise removal, tokenization and stop-word removal while preserving negation words.

### Phase 4: Feature Engineering
Applied TF-IDF with:
- Maximum features: 20,000
- N-gram range: (1, 2)
- Train-test split: 80:20
- Stratified sampling

### Phase 5: Model Building
Trained:
- Multinomial Naive Bayes
- Logistic Regression

### Phase 6: Model Evaluation and Optimization
Compared models using accuracy, precision, recall, F1-score and confusion matrices.

**Initial model results:**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 93.33% | 0.3218 |
| Logistic Regression | 86.84% | 0.5314 |

The Naive Bayes model predicted every review as positive, demonstrating why accuracy alone is misleading for imbalanced datasets.

The original Logistic Regression model was selected for deployment.

### Phase 7: Deployment
Developed an interactive Streamlit application that accepts customer reviews and displays predicted sentiment with class probability estimates.

### Phase 8: GitHub
Version-controlled and published the project using Git and GitHub.

## Project Structure

```text
Sentiment Analysis for Product Reviews/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── naive_bayes.pkl
│   ├── logistic_regression.pkl
│   ├── best_sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── notebooks/
├── reports/
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_optimization.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Launch the application from the project root:

```bash
python -m streamlit run app/app.py
```

5. Enter a customer review and click Analyze Sentiment.

## Limitations
- The dataset has severe class imbalance.
- Sentiment labels are derived from star ratings and may not always reflect actual textual sentiment.
- Neutral sentiment detection requires further improvement.
- Predicted probabilities are model estimates, not guaranteed confidence levels.

## Future Improvements
- Explore advanced NLP techniques and transformer-based models.
- Improve minority-class classification.
- Experiment with additional datasets.
- Improve dashboard visualizations.
- Deploy the application online.

## Author
Pranav Raj

**GitHub Repository:** https://github.com/pranavraj0562/sentiment-analysis-product-reviews
