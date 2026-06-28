# 🌱 Plant-Based Protein — India Market-Entry Validation Dashboard

An interactive **Streamlit** dashboard that validates the market-entry strategy for a new
plant-based protein brand in India, using a cleaned survey of **1,200 respondents**.

It moves from **descriptive → diagnostic → predictive** analytics and ends with founder-ready findings.

---

## What's inside

| Section | What it answers |
|---|---|
| **1 · Overview** | Headline KPIs, intent distribution, intent by positioning |
| **2 · Descriptive Analysis** | Consultant-style charts + **detailed cross-tabulation of Purchase Intent** by every demographic/behavioural cut (counts, 100%-stacked, % high-intent, index-vs-average) |
| **3 · Diagnostic Deep-Dive** | Is the market **health-, fitness-, value-, sustainability-, taste-, or trust-driven?** Each respondent scored on all six lenses; per-segment radar fingerprint, demographics, claims & triggers |
| **4 · Classification Models** | **KNN, Decision Tree, Random Forest, Gradient Boosting** with full feature engineering; leaderboard + feature importance |
| **5 · Model Evaluation** | Train/test accuracy, precision, recall, F1; **ROC curves**; **confusion matrices**; **% false-positive / false-negative** contribution; overfitting check |
| **6 · Sales Pipeline & Opportunity** | Validation-to-sales **funnel**, price/WTP sizing, **claim-lift message testing**, SKU × channel launch map, repeat-frequency (LTV) proxy, household-veto, and barrier teardown |
| **7 · Findings** | Validation verdict, market-bias read, GTM implications, model-reliability notes |

---

## Run locally

```bash
# 1. (optional) create a virtual environment
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. launch
streamlit run app.py
```

The app opens at `http://localhost:8501`. The dataset is bundled in `data/`, so no extra setup is needed.

---

## Deploy on Streamlit Community Cloud (free) via GitHub

1. **Create a GitHub repo** and push this folder:
   ```bash
   git init
   git add .
   git commit -m "Plant protein market-entry dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/plant-protein-dashboard.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** → *New app* → sign in with GitHub.
3. Pick your repo, branch `main`, main file `app.py`, click **Deploy**.
4. Streamlit Cloud reads `requirements.txt` automatically and gives you a public URL.

> Keep `data/plant_protein_clean_transformed.csv` in the repo (it's small) so the cloud app has its data.

---

## Project structure

```
plant_protein_dashboard/
├── app.py                  # Streamlit UI (6 sections)
├── core.py                 # shared logic: cleaning labels, drivers, feature engineering, models
├── generate_preview.py     # headless: exports static PNG figures + metrics.json (the "run it here" output)
├── requirements.txt
├── README.md
├── data/
│   └── plant_protein_clean_transformed.csv
└── preview/                # pre-rendered figures & metrics (generated)
```

---

## Method notes

- **Target:** `Intent_High` = 1 if Q21 Purchase Intent ≥ 4, else 0  (per the questionnaire's algorithm map).
- **Leakage control:** `Q21_Intent` (target source) and `Q22_Frequency` (post-liking behaviour) are excluded from predictors.
- **Feature engineering:** one-hot multi-selects; composite scores (motivation/barrier/attribute means, awareness counts); interaction features (`Mot_minus_Barrier`, `Total_Awareness`, `Engagement_Index`, `Behaviour_x_Motivation`); StandardScaler.
- **Validation:** stratified train/test split; metrics reported on the held-out test set; train–test accuracy gap shown as an overfitting check.
- **Reproducible:** test-size and random seed are adjustable in the sidebar.
