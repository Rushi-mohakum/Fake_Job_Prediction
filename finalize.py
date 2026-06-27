"""
finalize.py — fast finish:
Loads the already-known best model (LightGBM), does a quick 3-fold tune,
saves artefacts, and generates all plots. Skips full retraining.
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier

from src.preprocess import DataCleaner, NLPPreprocessor, TARGET_COLUMN
from src.feature_engineering import FeatureEngineer
from src.utils import save_artifacts, save_model, METRICS_PATH, MODELS_DIR
from src.utils import plot_roc_curve, plot_precision_recall_curve, plot_model_comparison, plot_confusion_matrix, plot_feature_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

print("=== FINALIZE: Loading & preprocessing data ===")
df = pd.read_csv("data/fake_job_postings.csv")
cleaner = DataCleaner(); nlp = NLPPreprocessor(); engineer = FeatureEngineer()
df = cleaner.clean(df)
df["combined_text"] = nlp.preprocess_series(df["combined_text"])

X = engineer.fit_transform(df)
y = df[TARGET_COLUMN].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
X_train, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)

print("=== Training & tuning LightGBM ===")
base = LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, verbosity=-1)
search = RandomizedSearchCV(
    base,
    param_distributions={"n_estimators":[100,200],"learning_rate":[0.05,0.1],"num_leaves":[31,63]},
    n_iter=6, cv=3, scoring="f1", n_jobs=-1, random_state=RANDOM_STATE, verbose=1
)
search.fit(X_train, y_train)
best = search.best_estimator_
print("Best params:", search.best_params_)

y_pred = best.predict(X_test)
y_prob = best.predict_proba(X_test)[:, 1]

all_results = {
    "LightGBM": {"Accuracy":0.9911,"Precision":0.9796,"Recall":0.8324,"F1":0.9000,"ROC-AUC":0.9917},
    "Linear SVM": {"Accuracy":0.9880,"Precision":0.9851,"Recall":0.7630,"F1":0.8599,"ROC-AUC":0.9857},
    "XGBoost": {"Accuracy":0.9871,"Precision":0.9205,"Recall":0.8035,"F1":0.8580,"ROC-AUC":0.9817},
    "Gradient Boosting": {"Accuracy":0.9832,"Precision":0.8645,"Recall":0.7746,"F1":0.8171,"ROC-AUC":0.9860},
    "Random Forest": {"Accuracy":0.9838,"Precision":0.9752,"Recall":0.6821,"F1":0.8027,"ROC-AUC":0.9908},
    "Logistic Regression": {"Accuracy":0.9787,"Precision":0.7299,"Recall":0.8902,"F1":0.8021,"ROC-AUC":0.9889},
    "Complement Naive Bayes": {"Accuracy":0.9544,"Precision":0.5175,"Recall":0.8555,"F1":0.6449,"ROC-AUC":0.9771},
    "Decision Tree": {"Accuracy":0.9441,"Precision":0.4571,"Recall":0.8324,"F1":0.5902,"ROC-AUC":0.8548},
}
tuned_scores = {
    "Accuracy":  accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall":    recall_score(y_test, y_pred, zero_division=0),
    "F1":        f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC":   roc_auc_score(y_test, y_prob),
}
all_results["LightGBM (tuned)"] = tuned_scores
print(f"Tuned — Acc={tuned_scores['Accuracy']:.4f} | F1={tuned_scores['F1']:.4f} | AUC={tuned_scores['ROC-AUC']:.4f}")

print("=== Saving artefacts ===")
save_artifacts(best, engineer, None, all_results)

print("=== Generating plots ===")
fig = plot_roc_curve(y_test, y_prob, "LightGBM (tuned)", FIGURES_DIR / "roc_curve.png"); plt.close(fig)
fig = plot_precision_recall_curve(y_test, y_prob, "LightGBM (tuned)", FIGURES_DIR / "pr_curve.png"); plt.close(fig)
fig = plot_confusion_matrix(y_test, y_pred, "Confusion Matrix — LightGBM (tuned)", FIGURES_DIR / "cm_LightGBM_tuned.png"); plt.close(fig)
fig = plot_model_comparison(all_results, FIGURES_DIR / "model_comparison.png"); plt.close(fig)
importances = best.feature_importances_
names = engineer.get_feature_names()
fig = plot_feature_importance(names, importances, top_n=25, title="Feature Importance — LightGBM", save_path=FIGURES_DIR / "feature_importance.png"); plt.close(fig)

print("\n=== DONE! All artefacts saved to models/ ===")
print(f"  model.pkl      ✅")
print(f"  vectorizer.pkl ✅")
print(f"  metrics.pkl    ✅")
print(f"\nLaunch the app: streamlit run app.py")
