
import streamlit as st
import joblib
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words
NEGATION_WORDS = {"not", "no", "never", "nor", "neither"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

# Load trained model and vectorizer
model = joblib.load("models/logistic_regression.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()
    tokens = [word for word in tokens if word not in STOP_WORDS]

    return " ".join(tokens)


# Application interface
st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Product Review Sentiment Analysis")

st.write(
    "Enter a customer product review to predict its sentiment."
)

review = st.text_area(
    "Customer Review",
    placeholder="Example: This product is excellent and worth buying!"
)

if st.button("Analyze Sentiment"):

    if review.strip():

        cleaned_review = clean_text(review)
        features = tfidf.transform([cleaned_review])

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        st.subheader("Prediction Result")

        if prediction == "Positive":
            st.success("😊 Positive Sentiment")
        elif prediction == "Negative":
            st.error("😞 Negative Sentiment")
        else:
            st.warning("😐 Neutral Sentiment")

        st.write("**Confidence scores:**")

        for label, probability in zip(
            model.classes_, probabilities
        ):
            st.write(f"{label}: {probability:.2%}")

    else:
        st.warning("Please enter a customer review.")
