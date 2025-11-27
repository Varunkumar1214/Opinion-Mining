from pathlib import Path
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "lr_tfidf_pipeline.joblib"

class SentimentModel:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Run train_model.py first."
            )
        self.pipeline = joblib.load(MODEL_PATH)
        # get labels from training; LogisticRegression stores classes_
        self.labels_ = list(self.pipeline.named_steps["clf"].classes_)

    def predict(self, text: str):
        proba = self.pipeline.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        label = self.labels_[idx]
        confidence = float(proba[idx])
        return label, confidence, proba.tolist()

    def explain(self, text: str, top_k: int = 10):
        """Simple coefficient-based explanation.

        For the predicted class, compute contribution of each token
        as coef[token] * tfidf_value for that token, then return top_k.
        """
        tfidf = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]

        X = tfidf.transform([text])
        # For binary classification, coef_ has shape (1, n_features)
        # Select row corresponding to predicted class
        proba = clf.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        label = self.labels_[idx]

        coef = clf.coef_[idx] if clf.coef_.shape[0] > 1 else clf.coef_[0]

        X_arr = X.toarray()[0]
        feature_names = tfidf.get_feature_names_out()

        contributions = []
        for i, value in enumerate(X_arr):
            if value != 0.0:
                contrib = coef[i] * value
                contributions.append(
                    {"token": feature_names[i], "contribution": float(contrib)}
                )

        # sort by absolute contribution
        contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        top = contributions[:top_k]
        return label, top
