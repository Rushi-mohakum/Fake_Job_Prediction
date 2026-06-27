"""
feature_engineering.py
=======================
Phase 4 — Feature Engineering

Class
-----
FeatureEngineer
    * TF-IDF vectorisation of combined text
    * One-Hot Encoding for categorical features
    * Standard scaling for numerical flags
    * Sparse matrix assembly into a final feature matrix
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (match preprocess.py)
# ---------------------------------------------------------------------------
CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

NUMERICAL_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]

TFIDF_PARAMS = {
    "max_features": 10_000,
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "min_df": 2,
    "analyzer": "word",
    "strip_accents": "unicode",
}


# ===========================================================================
# FeatureEngineer
# ===========================================================================
class FeatureEngineer:
    """
    Phase 4 Feature Engineering pipeline.

    Transforms a cleaned DataFrame into a scipy sparse feature matrix that
    combines TF-IDF text features, one-hot encoded categoricals, and scaled
    numerical columns.

    Attributes
    ----------
    tfidf : TfidfVectorizer
    ohe   : OneHotEncoder
    scaler: StandardScaler
    _fitted : bool
    feature_names_ : list[str]  (available after fitting)
    """

    def __init__(self) -> None:
        self.tfidf = TfidfVectorizer(**TFIDF_PARAMS)
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.scaler = StandardScaler(with_mean=False)   # sparse-safe
        self._fitted = False
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------
    # Fit methods
    # ------------------------------------------------------------------
    def fit_tfidf(self, texts: pd.Series) -> "FeatureEngineer":
        """Fit TF-IDF vectorizer on a text series."""
        logger.info("Fitting TF-IDF vectorizer (max_features=%d)…", TFIDF_PARAMS["max_features"])
        self.tfidf.fit(texts.fillna(""))
        return self

    def fit_ohe(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Fit One-Hot Encoder on categorical columns present in df."""
        cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
        logger.info("Fitting OHE on columns: %s", cols)
        self.ohe.fit(df[cols].fillna("Unknown"))
        return self

    def fit_scaler(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Fit StandardScaler on numerical columns."""
        cols = [c for c in NUMERICAL_COLUMNS if c in df.columns]
        logger.info("Fitting scaler on columns: %s", cols)
        self.scaler.fit(df[cols].fillna(0).values)
        return self

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit all three transformers at once.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain ``combined_text``, categorical, and numerical columns.
        """
        self.fit_tfidf(df["combined_text"])
        self.fit_ohe(df)
        self.fit_scaler(df)
        self._fitted = True
        self._build_feature_names(df)
        logger.info("FeatureEngineer fitted. Total features: %d", len(self.feature_names_))
        return self

    # ------------------------------------------------------------------
    # Transform methods
    # ------------------------------------------------------------------
    def transform_tfidf(self, texts: pd.Series) -> sp.csr_matrix:
        """TF-IDF transform a text series."""
        return self.tfidf.transform(texts.fillna(""))

    def transform_ohe(self, df: pd.DataFrame) -> sp.csr_matrix:
        """OHE transform categorical columns."""
        cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
        return self.ohe.transform(df[cols].fillna("Unknown"))

    def transform_scaler(self, df: pd.DataFrame) -> np.ndarray:
        """Scale numerical columns."""
        cols = [c for c in NUMERICAL_COLUMNS if c in df.columns]
        return self.scaler.transform(df[cols].fillna(0).values)

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        """
        Apply all transformers and return a single sparse feature matrix.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned DataFrame with ``combined_text`` column.

        Returns
        -------
        scipy.sparse.csr_matrix
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        tfidf_mat = self.transform_tfidf(df["combined_text"])
        ohe_mat = self.transform_ohe(df)
        num_mat = sp.csr_matrix(self.transform_scaler(df))

        X = sp.hstack([tfidf_mat, ohe_mat, num_mat], format="csr")
        logger.info("Feature matrix assembled: %s", X.shape)
        return X

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        """Convenience method: fit then transform."""
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_feature_names(self, df: pd.DataFrame) -> None:
        """Cache ordered list of all feature names (for SHAP / importance plots)."""
        tfidf_names = self.tfidf.get_feature_names_out().tolist()
        ohe_names = self.ohe.get_feature_names_out().tolist()
        num_names = [c for c in NUMERICAL_COLUMNS if c in df.columns]
        self.feature_names_ = tfidf_names + ohe_names + num_names

    def get_feature_names(self) -> list[str]:
        """Return the full ordered list of feature names."""
        if not self.feature_names_:
            raise RuntimeError("Call fit() first to build feature names.")
        return self.feature_names_


# ===========================================================================
# Standalone label encoder helper (used for the target variable if needed)
# ===========================================================================

def make_label_encoder() -> LabelEncoder:
    """Return a fresh LabelEncoder (not pre-fitted)."""
    return LabelEncoder()
