
from pathlib import Path
import re
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "best_model.joblib"
DATA = ROOT / "data"

def clean_text(value):
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"https?://\S+|www\\.\S+", " ", text)
    text = re.sub(r"^\s*Reuters\s*[-:]\s*", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

model = joblib.load(MODEL)

for filename, expected_label in [
    ("True.csv", 0),
    ("Fake.csv", 1)
]:
    df = pd.read_csv(DATA / filename)

    row = df.iloc[0]
    title = str(row.get("title", ""))
    article = str(row.get("text", ""))

    content = clean_text(title + " " + article)

    prediction = int(model.predict([content])[0])
    probabilities = model.predict_proba([content])[0]
    classes = list(model.classes_)

    print("\n" + "=" * 55)
    print("FILE:", filename)
    print("HEADLINE:", title)
    print("EXPECTED:", "REAL" if expected_label == 0 else "FAKE")
    print("PREDICTED:", "REAL" if prediction == 0 else "FAKE")
    print("FAKE PROBABILITY:",
          round(float(probabilities[classes.index(1)]) * 100, 2), "%")
    print("REAL PROBABILITY:",
          round(float(probabilities[classes.index(0)]) * 100, 2), "%")
    print("RESULT:", "CORRECT" if prediction == expected_label else "INCORRECT")

print("\nDataset sample testing completed.")
