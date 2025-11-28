# utils.py
import numpy as np
import joblib

def top_features_for_text(text, vectorizer, model, topn=8):
    v = vectorizer.transform([text])
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]  # logistic regression
        # multiply feature vector by coefficients to get contribution
        contrib = v.multiply(coefs).toarray()[0]
        top_idx = np.argsort(contrib)[-topn:][::-1]
        feature_names = vectorizer.get_feature_names_out()
        top = [(feature_names[i], float(contrib[i])) for i in top_idx if contrib[i] != 0]
        return top
    return []