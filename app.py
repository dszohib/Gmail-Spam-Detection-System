import streamlit as st
import joblib
import os
import sys

sys.path.append("src")

from preprocess import clean_text

MODEL_PATH = "models/spam_model.pkl"

st.set_page_config(page_title="Gmail Spam Detector", layout="wide")

st.title("📩 Gmail Spam Detection System")
st.write("This AI system detects whether an email is Spam or Ham (Not Spam).")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found. Train it first using: python src/train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

email_text = st.text_area("Paste Email Content Here", height=200)

if st.button("Check Email"):
    if email_text.strip() == "":
        st.warning("⚠️ Please enter email content.")
    else:
        cleaned = clean_text(email_text)

        prediction = model.predict([cleaned])[0]
        confidence = model.predict_proba([cleaned]).max()

        if prediction == "spam":
            st.error(f"🚨 SPAM DETECTED! (Confidence: {confidence:.2f})")
        else:
            st.success(f"✅ SAFE EMAIL (HAM) (Confidence: {confidence:.2f})")

        st.write("### Cleaned Text Preview")
        st.code(cleaned)
