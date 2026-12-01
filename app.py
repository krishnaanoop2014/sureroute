import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"


@st.cache_resource(show_spinner="Training the model (first visit only)...")
def load_model():
    train = pd.read_csv(BASE + "train.csv")
    test = pd.read_csv(BASE + "test.csv")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000),
    )
    model.fit(train.text, train.category)
    probs = model.predict_proba(test.text)
    correct = model.classes_[probs.argmax(1)] == test.category.values
    return model, probs.max(1), correct


def pretty(label):
    return label.replace("_", " ").capitalize()


st.set_page_config(page_title="SureRoute")
st.title("SureRoute")
st.write("Sorts bank support messages and sends uncertain ones to a human.")

try:
    model, confidence, correct = load_model()
except Exception as error:
    st.error(f"Could not load the data or train the model: {error}")
    st.stop()

threshold = st.sidebar.slider("Minimum confidence to automate", 0.1, 0.9, 0.5, 0.05)
sure = confidence >= threshold
st.sidebar.metric("Handled automatically", f"{sure.mean():.1%}")
st.sidebar.metric("Accuracy on those", f"{correct[sure].mean():.1%}" if sure.any() else "n/a")
st.sidebar.caption("Measured on the BANKING77 test set. English banking messages only.")

one, many = st.tabs(["One message", "CSV file"])

with one:
    message = st.text_area("Customer message", "I was charged twice for the same purchase", max_chars=1000)
    if message.strip():
        probs = model.predict_proba([message])[0]
        top = probs.argsort()[::-1][:3]
        if probs[top[0]] >= threshold:
            st.success(f"Route automatically: {pretty(model.classes_[top[0]])}")
        else:
            st.warning("Not sure. Send to a human, with these suggestions.")
        st.table(pd.DataFrame({
            "Problem type": [pretty(model.classes_[i]) for i in top],
            "Confidence": [f"{probs[i]:.0%}" for i in top],
        }))

with many:
    upload = st.file_uploader("CSV with a column named 'text'", type="csv")
    if upload:
        try:
            data = pd.read_csv(upload)
            texts = data["text"].fillna("").astype(str)
            if texts.empty:
                raise ValueError("no rows")
        except Exception:
            st.error("Could not read the file. It needs rows and a column named 'text'.")
        else:
            probs = model.predict_proba(texts)
            data["prediction"] = model.classes_[probs.argmax(1)]
            data["confidence"] = probs.max(1).round(3)
            automate = (probs.max(1) >= threshold) & (texts.str.strip() != "")
            data["action"] = automate.map({True: "automate", False: "human review"})
            st.dataframe(data)
            st.download_button("Download results", data.to_csv(index=False), "results.csv")
