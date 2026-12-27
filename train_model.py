from pathlib import Path
import re, json, warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA, MODELS, RESULTS = ROOT/"data", ROOT/"models", ROOT/"results"
for folder in (MODELS, RESULTS): folder.mkdir(exist_ok=True)

def clean_text(value):
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"https?://\S+|www\\.\S+", " ", text)
    text = re.sub(r"^\s*Reuters\s*[-:]\s*", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

def load_data():
    fp, tp = DATA/"Fake.csv", DATA/"True.csv"
    if not fp.exists() or not tp.exists():
        raise FileNotFoundError("Put Fake.csv and True.csv inside the data folder.")
    fake, real = pd.read_csv(fp), pd.read_csv(tp)
    for name, frame in (("Fake.csv", fake), ("True.csv", real)):
        if "text" not in frame.columns: raise ValueError(f"{name} must have a 'text' column.")
        if "title" not in frame.columns: frame["title"] = ""
    fake["label"], real["label"] = 1, 0
    df = pd.concat([fake, real], ignore_index=True)
    df["content"] = (df["title"].fillna("").astype(str)+" "+df["text"].fillna("").astype(str)).map(clean_text)
    df = df[df.content.str.len() > 30].copy()
    before = len(df)
    df["dedupe"] = df.content.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates("dedupe").drop(columns="dedupe").reset_index(drop=True)
    print(f"Usable rows: {len(df):,}; duplicates/empty removed: {before-len(df):,}")
    print("Class counts (0=real, 1=fake):\\n", df.label.value_counts().sort_index())
    return df

def make_pipe(estimator):
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000,
                                  ngram_range=(1,2), min_df=2, max_df=0.98,
                                  sublinear_tf=True)),
        ("classifier", estimator)
    ])

def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df.content, df.label, test_size=0.20, random_state=42, stratify=df.label)
    estimators = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "multinomial_naive_bayes": MultinomialNB(alpha=0.5),
        "support_vector_machine": CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=42), cv=3)
    }
    rows = []
    for name, estimator in estimators.items():
        print(f"\\nTraining {name} ...")
        pipe = make_pipe(estimator)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        row = {"Algorithm": name, "Accuracy": accuracy_score(y_test,pred),
               "Precision": precision_score(y_test,pred,zero_division=0),
               "Recall": recall_score(y_test,pred,zero_division=0),
               "F1-score": f1_score(y_test,pred,zero_division=0)}
        rows.append(row)
        print(pd.Series(row).to_string())
        print(classification_report(y_test,pred,target_names=["Real","Fake"],zero_division=0))
        joblib.dump(pipe, MODELS/f"{name}.joblib")
        cm = confusion_matrix(y_test,pred,labels=[0,1])
        plt.figure(figsize=(5,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
                    xticklabels=["Real","Fake"],yticklabels=["Real","Fake"])
        plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(name)
        plt.tight_layout(); plt.savefig(RESULTS/f"confusion_matrix_{name}.png",dpi=160); plt.close()
    result = pd.DataFrame(rows).sort_values("F1-score",ascending=False)
    result.to_csv(RESULTS/"model_comparison.csv",index=False)
    best = result.iloc[0].Algorithm
    joblib.dump(joblib.load(MODELS/f"{best}.joblib"),MODELS/"best_model.joblib")
    metadata = {"best_model":best,"label_mapping":{"0":"Real","1":"Fake"},
                "test_size":0.20,"random_state":42,"rows_used":len(df)}
    (MODELS/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("\\nFINAL COMPARISON\\n",result.to_string(index=False))
    print("\\nResults saved in results/model_comparison.csv")
    print("Models saved in models/. Use measured values only in your paper.")

if __name__ == "__main__": main()
