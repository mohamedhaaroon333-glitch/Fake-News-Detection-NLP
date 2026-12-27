
import re
import pandas as pd
import joblib
from lime.lime_text import LimeTextExplainer

# Load the trained model
model = joblib.load("models/best_model.joblib")

# Same cleaning approach used during training
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"^\s*\[?Reuters\]?\s*[-:]\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# LIME class order: 0 = Real, 1 = Fake
explainer = LimeTextExplainer(
    class_names=["Real", "Fake"]
)

# Test one real and one fake article
samples = [
    ("True.csv", 0, "REAL"),
    ("Fake.csv", 1, "FAKE")
]

for filename, expected, label_name in samples:
    print("\n" + "=" * 60)
    print("DATASET:", filename)

    df = pd.read_csv("data/" + filename)

    row = df.iloc[0]
    title = str(row.get("title", ""))
    article = str(row.get("text", ""))

    news = clean_text(title + " " + article)

    prediction = int(model.predict([news])[0])
    probabilities = model.predict_proba([news])[0]

    print("HEADLINE:", title)
    print("EXPECTED:", label_name)
    print("PREDICTED:", "FAKE" if prediction == 1 else "REAL")
    print("REAL PROBABILITY:", round(probabilities[0] * 100, 2), "%")
    print("FAKE PROBABILITY:", round(probabilities[1] * 100, 2), "%")

    # Generate LIME explanation
    explanation = explainer.explain_instance(
        news,
        model.predict_proba,
        num_features=10,
        labels=[prediction],
        num_samples=1200
    )

    print("\nTOP LIME EXPLANATION TERMS:")
    for word, weight in explanation.as_list(label=prediction):
        print(f"{word}: {weight:.4f}")

    # Save explanation as HTML
    output_file = (
        "results/lime_explanation_real.html"
        if expected == 0
        else "results/lime_explanation_fake.html"
    )

    explanation.save_to_file(output_file)
    print("SAVED:", output_file)

print("\nLIME EXPLAINABILITY TEST COMPLETED.")
