WINDOWS QUICK START

1) Extract this ZIP.
2) Put Fake.csv and True.csv in the data folder.
3) Open the extracted folder in File Explorer. Click the address bar, type powershell, press Enter.
4) Run:
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
5) Train all models:
   python train_model.py
6) Open results/model_comparison.csv for actual measured metrics.
7) Run the web app:
   python -m streamlit run app.py

Optional:
   python robustness_check.py

If 'python' is not recognised, use 'py' instead.
Run commands from this project folder, not another directory.
CSV files must contain a 'text' column; title is optional.

IMPORTANT RESEARCH NOTES:
- Label convention: fake=1, real=0.
- TF-IDF is fitted inside the pipeline on training data only.
- The robustness_check script tests harmless formatting changes only. It does NOT establish unseen-topic generalisation.
- Do not invent or guess metrics. Use the generated CSV values.
- LIME explanations describe model behaviour, not whether the article is factually true.
- Discuss ISOT's source and time-period limitations in the paper.
