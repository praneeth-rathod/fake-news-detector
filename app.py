from flask import Flask, render_template, request, jsonify
import pickle
import re
import string
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

model_path = os.path.join(BASE_DIR, "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

if not os.path.exists(model_path):
    raise FileNotFoundError("model.pkl not found. Run train_model.py first.")

if not os.path.exists(vectorizer_path):
    raise FileNotFoundError("vectorizer.pkl not found. Run train_model.py first.")

with open(model_path, "rb") as model_file:
    model = pickle.load(model_file)

with open(vectorizer_path, "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "news" not in data:
            return jsonify({"error": "No news text provided"}), 400

        news_text = data["news"]

        if not news_text.strip():
            return jsonify({"error": "Please enter some news text"}), 400

        cleaned_text = clean_text(news_text)
        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]

        # Confidence using decision_function
        if hasattr(model, "decision_function"):
            raw_confidence = float(model.decision_function(vectorized_text)[0])
            confidence = min(round(abs(raw_confidence) * 100, 2), 99.99)
        else:
            confidence = 85.0

        return jsonify({
            "prediction": prediction,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)