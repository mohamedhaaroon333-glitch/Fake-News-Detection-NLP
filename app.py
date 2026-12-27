
from pathlib import Path
import re
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def clean_text(value):
    text = str(value)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(
        r"^\s*Reuters\s*[-:]\s*",
        " ",
        text,
        flags=re.I
    )
    return re.sub(r"\s+", " ", text).strip()

st.title("📰 Fake News Detection System")
st.write("An NLP and Machine Learning based application.")

st.info(
    "This application predicts whether news resembles "
    "the examples learned from the ISOT dataset. "
    "It does not independently verify factual truth."
)

try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

title = st.text_input("Enter News Headline")
article = st.text_area("Paste News Article", height=250)

if st.button("Detect News"):
    content = clean_text(title + " " + article)

    if len(content) < 20:
        st.warning("Please enter a longer news article.")
    else:
        prediction = int(model.predict([content])[0])
        probabilities = model.predict_proba([content])[0]
        classes = list(model.classes_)

        fake_prob = float(
            probabilities[classes.index(1)]
        ) * 100

        real_prob = float(
            probabilities[classes.index(0)]
        ) * 100

        if prediction == 1:
            st.error("Prediction: FAKE NEWS")
        else:
            st.success("Prediction: REAL NEWS")

        st.subheader("Prediction Probabilities")
        st.write(f"Fake: {fake_prob:.2f}%")
        st.progress(int(round(fake_prob)))

        st.write(f"Real: {real_prob:.2f}%")
        st.progress(int(round(real_prob)))

        st.caption(
            "These are model estimates, not proof of factual truth."
        )
