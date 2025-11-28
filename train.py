
import os
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
from tqdm import tqdm

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    print("Loading IMDB dataset via Hugging Face 'datasets' (may download ~80MB)...")
    ds = load_dataset("imdb")
    texts = ds["train"]["text"]
    labels = ds["train"]["label"]
    # use subset to be fast for demo; for better model train on full set
    return texts, labels

def train_and_save():
    texts, labels = load_data()
    # quick split
    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.15, random_state=42)

    print("Fitting TF-IDF vectorizer...")
    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1,2), stop_words="english")
    X_train_tfidf = vec.fit_transform(X_train)
    X_val_tfidf = vec.transform(X_val)

    print("Training Logistic Regression...")
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X_train_tfidf, y_train)

    print("Evaluating...")
    preds = clf.predict(X_val_tfidf)
    print("Accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds, target_names=["negative", "positive"]))

    # Save artifacts
    joblib.dump(clf, os.path.join(MODEL_DIR, "model.joblib"))
    joblib.dump(vec, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    print("Saved model and vectorizer to /models")

if __name__ == "__main__":
    train_and_save()
