"""
core.py — Shared analysis logic for the Plant-Based Protein Market-Entry dashboard.
Used by both app.py (Streamlit) and generate_preview.py (headless figure export).

Keeps feature engineering and model training identical across the live dashboard
and the static preview so results never diverge.
"""
import os
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Label maps (decode numeric survey codes for readable charts / cross-tabs)
# ----------------------------------------------------------------------------
AGE = {1: "18-24", 2: "25-34", 3: "35-44", 4: "45-54", 5: "55+"}
INCOME = {1: "<30k", 2: "30-50k", 3: "50-100k", 4: "100-200k", 5: ">200k"}
CITY = {1: "Metro", 2: "Tier 1", 3: "Tier 2", 4: "Tier 3/Town"}
EDU = {1: "High school-", 2: "Bachelor", 3: "Master/Prof", 4: "Doctorate"}
DIET = {1: "Vegetarian", 2: "Eggetarian", 3: "Flexitarian", 4: "Non-veg"}
EXERCISE = {1: "0 days", 2: "1-2 days", 3: "3-4 days", 4: "5-6 days", 5: "Daily"}
PURCHASE = {1: "Never", 2: "Rarely", 3: "Monthly", 4: "Weekly", 5: "Daily"}
WTP = {1: "<50", 2: "50-100", 3: "100-150", 4: "150-200", 5: ">200"}
POSITIONING = {1: "Fitness", 2: "Eco", 3: "Family", 4: "Affordable/Bharat", 5: "Traditional taste"}
DECISION = {1: "Self", 2: "Spouse", 3: "Parents/in-laws", 4: "Joint", 5: "Someone else"}

# The six motivation "lenses" the founder asked us to test, mapped to source cols.
DRIVER_MAP = {
    "Health-driven":        ["Q12_Motivation_Health", "Q12_Motivation_Heart", "Q8_HealthConscious"],
    "Fitness/Performance":  ["Q12_Motivation_Muscle", "Q12_Motivation_Energy", "Q12_Motivation_Weight"],
    "Value-driven":         ["Q19_Attr_Price"],            # higher price-importance = more value-sensitive
    "Sustainability":       ["Q12_Motivation_Eco", "Q12_Motivation_Animal", "Q9_EcoConcern"],
    "Taste-driven":         ["Q19_Attr_Taste", "Q19_Attr_IndianFlavor"],
    "Trust-driven":         ["Q19_Attr_BrandTrust", "Q19_Attr_Natural"],
}

LEAK_COLS = ["Respondent_ID", "Q21_Intent", "Intent_High", "Q22_Frequency"]


def find_data(path=None):
    """Locate the cleaned CSV in common locations."""
    cands = [
        path,
        os.path.join(os.path.dirname(__file__), "data", "plant_protein_clean_transformed.csv"),
        "data/plant_protein_clean_transformed.csv",
        "plant_protein_clean_transformed.csv",
    ]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("plant_protein_clean_transformed.csv not found in data/ folder.")


def load_data(path=None):
    df = pd.read_csv(find_data(path))
    return df


def add_readable(df):
    """Add decoded label columns used by descriptive/diagnostic charts."""
    d = df.copy()
    d["Age"] = d["Q1_Age"].map(AGE)
    d["Income"] = d["Q2_Income"].map(INCOME)
    d["City"] = d["Q3_City"].map(CITY)
    d["Education"] = d["Q5_Education"].map(EDU)
    d["Diet"] = d["Q6_Diet"].map(DIET)
    d["Exercise"] = d["Q7_Exercise"].map(EXERCISE)
    d["CurrentPurchase"] = d["Q16_CurrentPurchase"].map(PURCHASE)
    d["WTP"] = d["Q20_WTP"].map(WTP)
    d["Positioning"] = d["Q24_Positioning"].map(POSITIONING)
    d["DecisionMaker"] = d["Q25_DecisionMaker"].map(DECISION)
    d["IntentLabel"] = np.where(d["Intent_High"] == 1, "High Intent (4-5)", "Low Intent (1-3)")
    return d


# ----------------------------------------------------------------------------
# Diagnostic: per-respondent driver scores (mean of standardized components)
# ----------------------------------------------------------------------------
def driver_scores(df):
    """Return DataFrame of z-scored driver strength per respondent (one col per driver)."""
    out = pd.DataFrame(index=df.index)
    for name, cols in DRIVER_MAP.items():
        cols = [c for c in cols if c in df.columns]
        block = df[cols].astype(float)
        z = (block - block.mean()) / (block.std(ddof=0) + 1e-9)
        out[name] = z.mean(axis=1)
    return out


def dominant_driver(df):
    """Assign each respondent to the driver with the highest standardized score."""
    ds = driver_scores(df)
    return ds.idxmax(axis=1), ds


# ----------------------------------------------------------------------------
# Feature engineering for supervised learning
# ----------------------------------------------------------------------------
def build_features(df):
    """
    Returns (X, y, feature_names).
    Drops target/leakage cols and redundant z-score columns.
    Adds a few interaction features that sharpen the High-Intent signal.
    """
    d = df.copy()
    y = d["Intent_High"].astype(int)

    drop = set(LEAK_COLS) | {c for c in d.columns if c.endswith("_z")}
    X = d.drop(columns=[c for c in drop if c in d.columns])

    # Engineered interactions (documented in README)
    if {"Mot_Mean", "Barrier_Mean"}.issubset(X.columns):
        X["Mot_minus_Barrier"] = X["Mot_Mean"] - X["Barrier_Mean"]      # net pull
    if {"Awareness_Count", "BrandAware_Count"}.issubset(X.columns):
        X["Total_Awareness"] = X["Awareness_Count"] + X["BrandAware_Count"]
    if {"Attr_Mean", "HealthEco_Mean"}.issubset(X.columns):
        X["Engagement_Index"] = (X["Attr_Mean"] + X["HealthEco_Mean"]) / 2
    if "Q16_CurrentPurchase" in X.columns and "Mot_Mean" in X.columns:
        X["Behaviour_x_Motivation"] = X["Q16_CurrentPurchase"] * X["Mot_Mean"]

    X = X.select_dtypes(include=[np.number]).fillna(0)
    return X, y, list(X.columns)


# ----------------------------------------------------------------------------
# Model training & evaluation
# ----------------------------------------------------------------------------
def get_models():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    return {
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=None,
                                                min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                        learning_rate=0.05, random_state=42),
    }


def train_and_evaluate(df, test_size=0.25, random_state=42):
    """
    Train all four classifiers and return a results dict with metrics,
    confusion matrices, ROC curves and feature importances.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, roc_auc_score, roc_curve, confusion_matrix)

    X, y, feat = build_features(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    results = {}
    for name, model in get_models().items():
        # KNN needs scaled features; tree-based are scale-invariant but scaling is harmless
        use_scaled = name == "KNN"
        Xtr = X_tr_s if use_scaled else X_tr.values
        Xte = X_te_s if use_scaled else X_te.values

        model.fit(Xtr, y_tr)
        p_tr = model.predict(Xtr)
        p_te = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]

        cm = confusion_matrix(y_te, p_te)
        tn, fp, fn, tp = cm.ravel()
        total = cm.sum()
        fpr, tpr, _ = roc_curve(y_te, proba)

        imp = None
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feat).sort_values(ascending=False)

        results[name] = {
            "train_acc": accuracy_score(y_tr, p_tr),
            "test_acc": accuracy_score(y_te, p_te),
            "precision": precision_score(y_te, p_te),
            "recall": recall_score(y_te, p_te),
            "f1": f1_score(y_te, p_te),
            "roc_auc": roc_auc_score(y_te, proba),
            "cm": cm,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "fp_pct": 100 * fp / total,
            "fn_pct": 100 * fn / total,
            "fpr": fpr, "tpr": tpr,
            "importances": imp,
        }
    meta = {
        "n_train": len(y_tr), "n_test": len(y_te),
        "n_features": X.shape[1], "pos_rate": float(y.mean()),
        "features": feat,
    }
    return results, meta
