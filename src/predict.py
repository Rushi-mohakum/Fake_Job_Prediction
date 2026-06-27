"""
predict.py
==========
Phase 9 — Inference / Prediction Module

Class
-----
JobFraudPredictor
    Loads saved model artefacts and provides:
    * predict()              → "Fake Job" | "Real Job"
    * predict_probability()  → float (confidence 0–1)
    * predict_with_shap()    → prediction + SHAP explanation dict

Usage
-----
    from src.predict import JobFraudPredictor

    predictor = JobFraudPredictor()
    result = predictor.predict({
        "title": "Software Engineer",
        "description": "Join our fast-growing startup…",
        ...
    })
    print(result)   # → "Real Job" or "Fake Job"

Standalone test
---------------
    python src/predict.py
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import DataCleaner, NLPPreprocessor, TEXT_COLUMNS, CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS
from src.utils import load_artifacts, METRICS_PATH, load_model

logger = logging.getLogger(__name__)

LABELS = {0: "Real Job ✅", 1: "Fake Job 🚨"}
LABEL_CLEAN = {0: "Real Job", 1: "Fake Job"}


# ===========================================================================
class JobFraudPredictor:
    """
    Inference wrapper around the saved model artefacts.

    Attributes
    ----------
    model      : fitted classifier
    engineer   : fitted FeatureEngineer (TF-IDF + OHE + scaler)
    nlp        : NLPPreprocessor
    cleaner    : DataCleaner
    _loaded    : bool
    """

    def __init__(self) -> None:
        self.model: Any = None
        self.engineer: Any = None
        self._loaded = False
        self.nlp = NLPPreprocessor()
        self.cleaner = DataCleaner()

    # ------------------------------------------------------------------
    def load_model(self) -> "JobFraudPredictor":
        """Load model and feature engineer from ``models/``."""
        logger.info("Loading model artefacts…")
        self.model, self.engineer, _ = load_artifacts()
        self._loaded = True
        logger.info("Artefacts loaded successfully.")
        return self

    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load_model()

    # ------------------------------------------------------------------
    def preprocess_text(self, text: str) -> str:
        """Apply full NLP preprocessing to a raw text string."""
        return self.nlp.preprocess(text)

    # ------------------------------------------------------------------
    def _build_dataframe(self, job_data: dict) -> pd.DataFrame:
        """
        Convert a job posting dict into a one-row DataFrame that matches
        the training schema (combines text, fills missing fields).
        """
        defaults = {col: "" for col in TEXT_COLUMNS}
        defaults.update({col: "Unknown" for col in CATEGORICAL_COLUMNS})
        defaults.update({col: 0 for col in NUMERICAL_COLUMNS})
        defaults.update(job_data)

        df = pd.DataFrame([defaults])
        df = self.cleaner.combine_text(df)

        # NLP preprocess combined_text
        df["combined_text"] = df["combined_text"].apply(self.nlp.preprocess)
        return df

    # ------------------------------------------------------------------
    def predict(self, job_data: dict) -> str:
        """
        Predict whether a job posting is fake or real.

        Parameters
        ----------
        job_data : dict
            Keys can include: title, company_profile, description,
            requirements, benefits, employment_type, required_experience,
            required_education, industry, function, location,
            telecommuting, has_company_logo, has_questions.

        Returns
        -------
        str
            ``"Fake Job"`` or ``"Real Job"``
        """
        self._ensure_loaded()
        df = self._build_dataframe(job_data)
        X = self.engineer.transform(df)
        pred = self.model.predict(X)[0]
        return LABEL_CLEAN[int(pred)]

    # ------------------------------------------------------------------
    def predict_probability(self, job_data: dict) -> dict[str, float]:
        """
        Return prediction probabilities for both classes.

        Returns
        -------
        dict
            ``{"Real Job": float, "Fake Job": float}``
        """
        self._ensure_loaded()
        df = self._build_dataframe(job_data)
        X = self.engineer.transform(df)
        try:
            proba = self.model.predict_proba(X)[0]
            return {"Real Job": float(proba[0]), "Fake Job": float(proba[1])}
        except AttributeError:
            # Decision function fallback (e.g., SVM)
            score = self.model.decision_function(X)[0]
            fake_prob = float(1 / (1 + np.exp(-score)))
            return {"Real Job": 1 - fake_prob, "Fake Job": fake_prob}

    # ------------------------------------------------------------------
    def predict_with_shap(
        self,
        job_data: dict,
        top_n: int = 10,
    ) -> dict:
        """
        Run prediction and compute SHAP feature attributions.

        Parameters
        ----------
        job_data : dict
            Input job posting.
        top_n : int
            Number of top features to return.

        Returns
        -------
        dict
            {
              "prediction": "Fake Job" | "Real Job",
              "probabilities": {"Real Job": float, "Fake Job": float},
              "shap_features": [(feature_name, shap_value), ...],
            }
        """
        self._ensure_loaded()
        df = self._build_dataframe(job_data)
        X = self.engineer.transform(df)

        prediction = self.predict(job_data)
        probabilities = self.predict_probability(job_data)

        shap_features: list[tuple[str, float]] = []
        try:
            import shap
            feature_names = self.engineer.get_feature_names()

            # Choose the right explainer
            model_type = type(self.model).__name__
            if model_type in ("RandomForestClassifier", "GradientBoostingClassifier",
                              "XGBClassifier", "LGBMClassifier", "DecisionTreeClassifier"):
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X)
                if isinstance(shap_values, list):
                    sv = shap_values[1][0]   # class=1 (fake)
                else:
                    sv = shap_values[0]
            else:
                # Linear explainer (works with sparse matrices)
                explainer = shap.LinearExplainer(self.model, X, feature_perturbation="interventional")
                shap_values = explainer.shap_values(X)
                sv = shap_values[0] if shap_values.ndim == 2 else shap_values

            idx = np.argsort(np.abs(sv))[-top_n:][::-1]
            shap_features = [(feature_names[i], float(sv[i])) for i in idx]

        except Exception as exc:
            logger.warning("SHAP computation failed: %s", exc)

        return {
            "prediction": prediction,
            "probabilities": probabilities,
            "shap_features": shap_features,
        }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

    sample_real = {
        "title": "Senior Software Engineer",
        "company_profile": "We are a Fortune 500 technology company headquartered in San Francisco.",
        "description": "We are looking for an experienced software engineer to join our backend team.",
        "requirements": "5+ years experience with Python, distributed systems, and cloud platforms.",
        "benefits": "Health insurance, 401k, unlimited PTO, remote work.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Computer Software",
        "function": "Engineering",
        "telecommuting": 1,
        "has_company_logo": 1,
        "has_questions": 1,
    }

    sample_fake = {
        "title": "MAKE $5000/WEEK WORKING FROM HOME!!!",
        "company_profile": "",
        "description": "Easy money! No experience needed! Just send us your bank details to get started.",
        "requirements": "None! Everyone qualifies!",
        "benefits": "Unlimited income potential!!!",
        "employment_type": "",
        "required_experience": "",
        "required_education": "",
        "industry": "",
        "function": "",
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_questions": 0,
    }

    predictor = JobFraudPredictor()

    for label, sample in [("REAL", sample_real), ("FAKE", sample_fake)]:
        print(f"\n--- Testing {label} sample ---")
        try:
            result = predictor.predict_with_shap(sample, top_n=5)
            print(f"  Prediction  : {result['prediction']}")
            print(f"  Probability : Real={result['probabilities']['Real Job']:.3f} | "
                  f"Fake={result['probabilities']['Fake Job']:.3f}")
            if result["shap_features"]:
                print("  Top SHAP features:")
                for feat, val in result["shap_features"]:
                    print(f"    {feat:30s}  {val:+.4f}")
        except FileNotFoundError:
            print("  Model not found. Run 'python src/train.py' first.")
