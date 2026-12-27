
from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Same cleaning function as train_model.py
def clean_text(value):
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"https?://\S+|www\\.\S+", " ", text)
    text = re.sub(r"^\s*Reuters\s*[-:]\s*", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


# Load datasets
fake = pd.read_csv(DATA / "Fake.csv")
real = pd.read_csv(DATA / "True.csv")

fake["label"] = 1
real["label"] = 0

df = pd.concat([fake, real], ignore_index=True)

# Prepare subject and article text
df["subject"] = df["subject"].fillna("").astype(str).str.strip().str.lower()
df["title"] = df["title"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str)

df["content"] = (
    df["title"] + " " + df["text"]
).apply(clean_text)

df = df[df["content"].str.len() > 80].copy()

# Remove exact duplicate content.
# Also remove content appearing with conflicting labels.
label_counts = df.groupby("content")["label"].nunique()
conflicting = label_counts[label_counts > 1].index
df = df[~df["content"].isin(conflicting)]
df = df.drop_duplicates(subset="content").copy()

# Hold out the paired politics subject categories
fake_test = df[
    (df["label"] == 1) & (df["subject"] == "politics")
]

real_test = df[
    (df["label"] == 0) & (df["subject"] == "politicsnews")
]

test_df = pd.concat([fake_test, real_test])

# All other subjects are used for training
train_df = df.drop(index=test_df.index)

print("=" * 60)
print("SUBJECT-HELD-OUT EVALUATION")
print("=" * 60)

print("\nTraining class counts:")
print(train_df["label"].value_counts().sort_index())

print("\nTesting class counts:")
print(test_df["label"].value_counts().sort_index())

print("\nTraining subject categories:")
print(train_df.groupby(["label", "subject"]).size())

print("\nHeld-out test subject categories:")
print(test_df.groupby(["label", "subject"]).size())

if train_df["label"].nunique() != 2:
    raise ValueError("Training data must contain both classes.")

if test_df["label"].nunique() != 2:
    raise ValueError("Held-out test data must contain both classes.")

if len(train_df) == 0 or len(test_df) == 0:
    raise ValueError("Training or test data is empty.")

# Train a fresh TF-IDF + calibrated Linear SVM pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True
    )),
    ("classifier", CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
        cv=3
    ))
])

print("\nTraining fresh model...")
model.fit(train_df["content"], train_df["label"])

# Evaluate only on held-out articles
y_true = test_df["label"]
y_pred = model.predict(test_df["content"])

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\n" + "=" * 60)
print("HELD-OUT EVALUATION RESULTS")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Real", "Fake"],
    zero_division=0
))

# Save metrics
metrics = pd.DataFrame([{
    "experiment": "subject_held_out_politics_proxy",
    "training_articles": len(train_df),
    "testing_articles": len(test_df),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}])

metrics.to_csv(
    RESULTS / "topic_evaluation_metrics.csv",
    index=False
)

# Save individual predictions
predictions = pd.DataFrame({
    "subject": test_df["subject"].values,
    "expected_label": y_true.values,
    "predicted_label": y_pred,
    "correct": (y_true.values == y_pred)
})

predictions.to_csv(
    RESULTS / "topic_evaluation_predictions.csv",
    index=False
)

# Save confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Subject-Held-Out Evaluation")
plt.tight_layout()
plt.savefig(
    RESULTS / "topic_evaluation_confusion_matrix.png",
    dpi=300
)
plt.close()

print("\nFiles saved:")
print("results/topic_evaluation_metrics.csv")
print("results/topic_evaluation_predictions.csv")
print("results/topic_evaluation_confusion_matrix.png")

print("\nSUBJECT-HELD-OUT EVALUATION COMPLETED.")
