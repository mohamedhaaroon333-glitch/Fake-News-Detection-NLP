"""Formatting-stability check only; NOT an unseen-topic experiment."""
from pathlib import Path
import pandas as pd, joblib
ROOT=Path(__file__).resolve().parent
model_path=ROOT/"models"/"best_model.joblib"
if not model_path.exists(): raise FileNotFoundError("Run train_model.py first.")
model=joblib.load(model_path)
fake=pd.read_csv(ROOT/"data"/"Fake.csv").assign(label=1)
real=pd.read_csv(ROOT/"data"/"True.csv").assign(label=0)
df=pd.concat([fake,real],ignore_index=True)
df["title"]=df.get("title","").fillna("").astype(str)
df["text"]=df["text"].fillna("").astype(str)
df["content"]=(df.title+" "+df.text).str.strip()
df=df[df.content.str.len()>80].sample(n=min(200,len(df)),random_state=42)
changed=["   "+x.upper().replace(" ","   ")+"   " for x in df.content]
p1=model.predict(df.content.tolist()); p2=model.predict(changed)
agreement=(p1==p2).mean()
pd.DataFrame({"original_prediction":p1,"perturbed_prediction":p2,"unchanged":p1==p2}).to_csv(
    ROOT/"results"/"formatting_robustness.csv",index=False)
print(f"Prediction agreement after formatting changes: {agreement:.1%}")
print("This is formatting stability, NOT cross-topic generalisation.")
