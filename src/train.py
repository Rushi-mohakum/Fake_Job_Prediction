"""
train.py
========
Phase 5–7 — Model Training, Class Imbalance Handling, Hyperparameter Tuning

Usage (standalone)
------------------
    python src/train.py

Expects ``data/fake_job_postings.csv`` relative to the project root.

Classes
-------
ModelTrainer
    * Loads & preprocesses data
    * Applies SMOTE after train/test split
    * Trains multiple classifiers
    * Evaluates and compares them
    * Selects the best model by F1 score
    * Runs RandomizedSearchCV on the best model
    * Saves all artefacts to ``models/``
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV

# Optional heavy boosters
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

warnings.filterwarnings("ignore")

# Make src importable when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DataCleaner, NLPPreprocessor, TARGET_COLUMN
from src.feature_engineering import FeatureEngineer
from src.utils import (
    save_artifacts, save_model,
    plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, plot_model_comparison,
    plot_feature_importance, MODELS_DIR, METRICS_PATH,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ===========================================================================
# Helper: build model zoo
# ===========================================================================
def _build_model_zoo() -> dict[str, Any]:
    """Return a dict of {name: estimator} for all classifiers."""
    zoo: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="saga", class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.1),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
        ),
    }
    if _HAS_XGB:
        zoo["XGBoost"] = XGBClassifier(
            n_estimators=200, use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=10, random_state=RANDOM_STATE, verbosity=0,
        )
    if _HAS_LGB:
        zoo["LightGBM"] = LGBMClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, verbosity=-1,
        )
    return zoo


# ===========================================================================
# Helper: build param grids for tuning
# ===========================================================================
def _param_grid_for(name: str) -> dict:
    grids: dict[str, dict] = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 5, 10],
            "solver": ["saga", "lbfgs"],
        },
        "Random Forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 20, None],
            "min_samples_split": [2, 5, 10],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 5, 7],
        },
        "XGBoost": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5, 7],
            "scale_pos_weight": [5, 10, 15],
        },
        "LightGBM": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "num_leaves": [31, 63],
        },
        "Linear SVM": {
            "base_estimator__C": [0.1, 1, 10],
        },
    }
    return grids.get(name, {"C": [1]})


# ===========================================================================
# ModelTrainer
# ===========================================================================
class ModelTrainer:
    """
    End-to-end training pipeline.

    Workflow
    --------
    1. load_data()
    2. preprocess()          — clean + NLP
    3. engineer_features()   — TF-IDF + OHE + scale
    4. split()               — stratified train/test
    5. apply_smote()         — oversample minority on train set
    6. train_all()           — fit all classifiers
    7. evaluate_all()        — score on test set
    8. select_best()         — pick by F1
    9. tune_best()           — RandomizedSearchCV
    10. save()               — persist artefacts
    """

    def __init__(self) -> None:
        self.cleaner = DataCleaner()
        self.nlp = NLPPreprocessor()
        self.engineer = FeatureEngineer()
        self.models: dict[str, Any] = _build_model_zoo()
        self.results: dict[str, dict[str, float]] = {}
        self.best_name: str = ""
        self.best_model: Any = None
        self.X_train = self.X_test = self.y_train = self.y_test = None

    # ------------------------------------------------------------------
    def load_data(self, path: Path | str = DATA_PATH) -> pd.DataFrame:
        """Load the CSV dataset."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"\nDataset not found at: {path}\n"
                "Please download 'fake_job_postings.csv' from:\n"
                "  https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction\n"
                f"and place it in: {path.parent}\n"
            )
        df = pd.read_csv(path)
        logger.info("Dataset loaded: %s rows × %s cols", *df.shape)
        logger.info("Class distribution:\n%s", df[TARGET_COLUMN].value_counts())
        return df

    # ------------------------------------------------------------------
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean data and apply NLP preprocessing to combined_text."""
        df = self.cleaner.clean(df)
        logger.info("Running NLP preprocessing…")
        df["combined_text"] = self.nlp.preprocess_series(df["combined_text"])
        return df

    # ------------------------------------------------------------------
    def engineer_features(self, df: pd.DataFrame):
        """Fit and transform features, return (X, y)."""
        X = self.engineer.fit_transform(df)
        y = df[TARGET_COLUMN].values
        logger.info("Feature matrix: %s | Positive rate: %.2f%%", X.shape, 100 * y.mean())
        return X, y

    # ------------------------------------------------------------------
    def split(self, X, y):
        """Stratified train/test split."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        logger.info(
            "Train: %d | Test: %d", self.X_train.shape[0], self.X_test.shape[0]
        )

    # ------------------------------------------------------------------
    def apply_smote(self) -> None:
        """Oversample minority class on the training set only."""
        logger.info("Applying SMOTE…")
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
        logger.info(
            "After SMOTE — Train shape: %s | Positive rate: %.2f%%",
            self.X_train.shape, 100 * self.y_train.mean(),
        )

    # ------------------------------------------------------------------
    def _score_model(self, model: Any, name: str) -> dict[str, float]:
        """Evaluate a fitted model on the held-out test set."""
        y_pred = model.predict(self.X_test)
        try:
            y_prob = model.predict_proba(self.X_test)[:, 1]
            roc_auc = roc_auc_score(self.y_test, y_prob)
        except AttributeError:
            y_prob = None
            roc_auc = float("nan")

        scores = {
            "Accuracy": accuracy_score(self.y_test, y_pred),
            "Precision": precision_score(self.y_test, y_pred, zero_division=0),
            "Recall": recall_score(self.y_test, y_pred, zero_division=0),
            "F1": f1_score(self.y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc,
        }

        # Save confusion matrix
        fig = plot_confusion_matrix(
            self.y_test, y_pred,
            title=f"Confusion Matrix — {name}",
            save_path=FIGURES_DIR / f"cm_{name.replace(' ', '_')}.png",
        )
        import matplotlib.pyplot as plt
        plt.close(fig)

        return scores

    # ------------------------------------------------------------------
    def train_all(self) -> None:
        """Fit every model in the zoo on the SMOTE-balanced training set."""
        logger.info("Training %d models…", len(self.models))
        for name, model in self.models.items():
            logger.info("  → Fitting: %s", name)
            try:
                model.fit(self.X_train, self.y_train)
                scores = self._score_model(model, name)
                self.results[name] = scores
                logger.info(
                    "     Acc=%.4f | F1=%.4f | AUC=%.4f",
                    scores["Accuracy"], scores["F1"], scores["ROC-AUC"],
                )
            except Exception as exc:
                logger.warning("  ✗ %s failed: %s", name, exc)

    # ------------------------------------------------------------------
    def print_comparison_table(self) -> None:
        """Pretty-print results as a pandas DataFrame."""
        df = pd.DataFrame(self.results).T.sort_values("F1", ascending=False)
        print("\n" + "=" * 70)
        print("MODEL COMPARISON TABLE")
        print("=" * 70)
        print(df.to_string(float_format="{:.4f}".format))
        print("=" * 70)

    # ------------------------------------------------------------------
    def select_best(self) -> str:
        """Return the name of the model with the highest F1 score."""
        self.best_name = max(self.results, key=lambda n: self.results[n]["F1"])
        self.best_model = self.models[self.best_name]
        logger.info("Best model: %s (F1=%.4f)", self.best_name, self.results[self.best_name]["F1"])
        return self.best_name

    # ------------------------------------------------------------------
    def tune_best(self) -> None:
        """Run RandomizedSearchCV on the best model and update self.best_model."""
        param_grid = _param_grid_for(self.best_name)
        logger.info("Tuning %s with RandomizedSearchCV…", self.best_name)
        search = RandomizedSearchCV(
            self.models[self.best_name],
            param_distributions=param_grid,
            n_iter=6,
            cv=3,
            scoring="f1",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1,
        )
        try:
            search.fit(self.X_train, self.y_train)
            self.best_model = search.best_estimator_
            scores = self._score_model(self.best_model, f"{self.best_name}_tuned")
            self.results[f"{self.best_name} (tuned)"] = scores
            logger.info("Tuning complete. Best params: %s", search.best_params_)
            logger.info(
                "Tuned F1=%.4f | AUC=%.4f", scores["F1"], scores["ROC-AUC"]
            )
        except Exception as exc:
            logger.warning("Tuning failed: %s — using untuned model.", exc)

    # ------------------------------------------------------------------
    def save_plots(self) -> None:
        """Save ROC, PR, comparison, and feature-importance plots."""
        import matplotlib.pyplot as plt

        # Use best model for curves
        try:
            y_prob = self.best_model.predict_proba(self.X_test)[:, 1]
            fig = plot_roc_curve(
                self.y_test, y_prob, self.best_name,
                save_path=FIGURES_DIR / "roc_curve.png"
            )
            plt.close(fig)
            fig = plot_precision_recall_curve(
                self.y_test, y_prob, self.best_name,
                save_path=FIGURES_DIR / "pr_curve.png"
            )
            plt.close(fig)
        except AttributeError:
            pass

        # Model comparison chart
        fig = plot_model_comparison(self.results, save_path=FIGURES_DIR / "model_comparison.png")
        plt.close(fig)

        # Feature importance (tree-based models)
        if hasattr(self.best_model, "feature_importances_"):
            importances = self.best_model.feature_importances_
            names = self.engineer.get_feature_names()
            fig = plot_feature_importance(
                names, importances, top_n=25,
                title=f"Feature Importance — {self.best_name}",
                save_path=FIGURES_DIR / "feature_importance.png",
            )
            plt.close(fig)
        elif hasattr(self.best_model, "coef_"):
            importances = np.abs(self.best_model.coef_[0])
            names = self.engineer.get_feature_names()
            fig = plot_feature_importance(
                names, importances, top_n=25,
                title=f"Coefficient Magnitudes — {self.best_name}",
                save_path=FIGURES_DIR / "feature_importance.png",
            )
            plt.close(fig)

        logger.info("All plots saved to %s", FIGURES_DIR)

    # ------------------------------------------------------------------
    def save(self) -> None:
        """Persist model, vectorizer, label encoder, and metrics."""
        save_artifacts(
            model=self.best_model,
            vectorizer=self.engineer,
            label_encoder=None,         # not needed for binary target
            metrics=self.results,
        )
        logger.info("Artefacts saved.")

    # ------------------------------------------------------------------
    def run(self) -> None:
        """Execute the full training pipeline end-to-end."""
        logger.info("=== Fake Job Detection — Training Pipeline ===")
        df = self.load_data()
        df = self.preprocess(df)
        X, y = self.engineer_features(df)
        self.split(X, y)
        self.apply_smote()
        self.train_all()
        self.print_comparison_table()
        self.select_best()
        self.tune_best()
        self.save_plots()
        self.save()
        logger.info("=== Pipeline complete! ===")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
