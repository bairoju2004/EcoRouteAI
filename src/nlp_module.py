"""
nlp_module.py
-------------
Step 5 of EcoRoute AI pipeline.

Purpose:
    Tag driver/dispatch text logs with hazard categories:
    Pothole / Traffic / Weather / Blocked / None

    Two implementation options - pick ONE:

    Option A (recommended if short on time):
        TF-IDF + Logistic Regression trained on your own labeled samples
        (data/raw/driver_logs.csv with columns: text, label)

    Option B (no training needed):
        HuggingFace zero-shot classification pipeline using a pretrained model.

Run:
    python src/nlp_module.py
"""

CANDIDATE_LABELS = ["Pothole", "Traffic", "Weather", "Blocked", "None"]


# ---------- Option A: TF-IDF + Logistic Regression ----------
def train_classical_classifier(csv_path="data/raw/driver_logs.csv"):
    """
    Train a TF-IDF + Logistic Regression classifier on labeled driver/dispatch text.
    Expects a CSV with columns: text, label
    """
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=500)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    acc = clf.score(X_test_vec, y_test)
    print(f"Classical NLP classifier test accuracy: {acc:.3f}")
    return vectorizer, clf


# ---------- Option B: HuggingFace zero-shot (no training) ----------
def zero_shot_tag(text):
    """Tag a single text string using a pretrained zero-shot classifier. No training needed."""
    from transformers import pipeline

    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    result = classifier(text, candidate_labels=CANDIDATE_LABELS)
    return result["labels"][0], result["scores"][0]  # top label, confidence


def get_hazard_score(text, method="zero_shot"):
    """Unified interface used by optimizer.py to get a hazard tag for a text segment."""
    if method == "zero_shot":
        label, score = zero_shot_tag(text)
    else:
        raise NotImplementedError("Plug in your trained classical classifier here.")
    return label, score


if __name__ == "__main__":
    sample = "Heavy pothole near the junction after the bridge, drive slow."
    label, score = get_hazard_score(sample, method="zero_shot")
    print(f"Text: {sample}\nPredicted hazard: {label} (confidence={score:.2f})")
