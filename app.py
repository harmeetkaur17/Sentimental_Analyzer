# app.py
import os
from flask import Flask, render_template, request, jsonify
import joblib
from utils import top_features_for_text

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
VECT_PATH = os.path.join(MODEL_DIR, "vectorizer.joblib")

app = Flask(__name__)

# Load at startup
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

LABELS = {0: "Negative", 1: "Positive"}

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form.get("text") or (request.json and request.json.get("text"))
    if not data:
        return jsonify({"error": "No text provided"}), 400

    X = vectorizer.transform([data])
    prob = model.predict_proba(X)[0]
    pred = int(model.predict(X)[0])
    top_feats = top_features_for_text(data, vectorizer, model, topn=6)
    res = {
        "label": LABELS[pred],
        "probability": float(prob[pred]),
        "top_features": top_feats
    }
    return jsonify(res)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
