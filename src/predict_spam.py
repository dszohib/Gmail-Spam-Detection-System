import joblib
from preprocess import clean_text

MODEL_PATH = "models/spam_model.pkl"

def predict_email(text):
    model = joblib.load(MODEL_PATH)
    text = clean_text(text)

    pred = model.predict([text])[0]
    prob = model.predict_proba([text]).max()

    return pred, round(prob, 3)


if __name__ == "__main__":
    sample_email = "Congratulations! You won a free iPhone. Click now."
    pred, prob = predict_email(sample_email)

    print("📩 Email:", sample_email)
    print("🔍 Prediction:", pred)
    print("📊 Confidence:", prob)
