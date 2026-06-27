"""
preprocess.py
=============
Phase 2 & 3 — Data Cleaning and NLP Preprocessing

Classes
-------
DataCleaner      : Handles missing values, duplicates, and text column merging.
NLPPreprocessor  : Full NLP pipeline (lowercase → HTML strip → URL removal →
                   punctuation/number removal → stopwords → lemmatization).
"""

import re
import string
import logging

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Ensure required NLTK data is available
# ---------------------------------------------------------------------------
_NLTK_PACKAGES = ["stopwords", "wordnet", "punkt", "punkt_tab", "omw-1.4"]

def _download_nltk_data() -> None:
    """Download NLTK resources if not already present."""
    for pkg in _NLTK_PACKAGES:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if pkg.startswith("punkt") else f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


_download_nltk_data()

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]

CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

NUMERICAL_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]

TARGET_COLUMN = "fraudulent"


# ===========================================================================
# DataCleaner
# ===========================================================================
class DataCleaner:
    """
    Phase 2 — Data Cleaning.

    Responsibilities
    ----------------
    * Fill missing values in text and categorical columns.
    * Remove duplicate rows.
    * Combine multiple text columns into a single ``combined_text`` column.
    * Convert boolean/integer flags to the correct dtype.

    Parameters
    ----------
    text_fill : str
        Placeholder for missing text columns (default ``""``).
    categorical_fill : str
        Placeholder for missing categorical columns (default ``"Unknown"``).
    """

    def __init__(self, text_fill: str = "", categorical_fill: str = "Unknown") -> None:
        self.text_fill = text_fill
        self.categorical_fill = categorical_fill

    # ------------------------------------------------------------------
    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill NaN values.

        * Text columns   → empty string (will be treated as absent text)
        * Categorical    → ``"Unknown"``
        * Numerical flags→ 0 (assume absence)
        """
        df = df.copy()
        for col in TEXT_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna(self.text_fill)

        for col in CATEGORICAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna(self.categorical_fill)

        for col in NUMERICAL_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)

        logger.info("Missing values handled.")
        return df

    # ------------------------------------------------------------------
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop fully duplicated rows and reset the index."""
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info("Removed %d duplicate rows.", before - len(df))
        return df

    # ------------------------------------------------------------------
    def combine_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge text columns into a single ``combined_text`` column.

        combined_text = title + company_profile + description
                        + requirements + benefits
        """
        df = df.copy()
        cols = [c for c in TEXT_COLUMNS if c in df.columns]
        df["combined_text"] = df[cols].apply(
            lambda row: " ".join(str(v) for v in row.values if v), axis=1
        )
        logger.info("Created 'combined_text' from columns: %s", cols)
        return df

    # ------------------------------------------------------------------
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full cleaning pipeline:
        handle_missing → remove_duplicates → combine_text.
        """
        df = self.handle_missing(df)
        df = self.remove_duplicates(df)
        df = self.combine_text(df)
        logger.info("Data cleaning complete. Shape: %s", df.shape)
        return df


# ===========================================================================
# NLPPreprocessor
# ===========================================================================
class NLPPreprocessor:
    """
    Phase 3 — NLP Text Preprocessing.

    Pipeline (in order)
    -------------------
    1. Lowercase
    2. Remove HTML tags
    3. Remove URLs
    4. Remove numbers
    5. Remove punctuation & special characters
    6. Tokenize
    7. Remove stopwords
    8. Lemmatize
    9. Rejoin tokens

    Parameters
    ----------
    language : str
        NLTK stopwords language (default ``"english"``).
    custom_stopwords : set, optional
        Additional stopwords to remove on top of NLTK defaults.
    """

    def __init__(
        self,
        language: str = "english",
        custom_stopwords: set | None = None,
    ) -> None:
        self._stop_words = set(stopwords.words(language))
        if custom_stopwords:
            self._stop_words |= custom_stopwords
        self._lemmatizer = WordNetLemmatizer()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _remove_html(text: str) -> str:
        """Strip HTML/XML tags."""
        return re.sub(r"<[^>]+>", " ", text)

    @staticmethod
    def _remove_urls(text: str) -> str:
        """Remove http/https URLs and www links."""
        return re.sub(r"http\S+|www\.\S+", " ", text)

    @staticmethod
    def _remove_numbers(text: str) -> str:
        """Remove standalone numbers."""
        return re.sub(r"\b\d+\b", " ", text)

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        """Remove punctuation and non-alphanumeric characters."""
        text = re.sub(r"[^\w\s]", " ", text)          # punctuation
        text = re.sub(r"[^a-zA-Z\s]", " ", text)      # residual special chars
        return text

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def clean_text(self, text: str) -> str:
        """
        Apply all regex-based cleaning steps (no tokenization yet).

        Returns
        -------
        str
            Cleaned, lowercased text.
        """
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = self._remove_html(text)
        text = self._remove_urls(text)
        text = self._remove_numbers(text)
        text = self._remove_punctuation(text)
        text = self._normalize_whitespace(text)
        return text

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a cleaned text string."""
        return word_tokenize(text)

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Remove stopwords from a token list."""
        return [t for t in tokens if t not in self._stop_words]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        """Lemmatize each token."""
        return [self._lemmatizer.lemmatize(t) for t in tokens]

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline: clean → tokenize → stopwords → lemmatize → join.

        Parameters
        ----------
        text : str
            Raw input text.

        Returns
        -------
        str
            Fully preprocessed text ready for vectorization.
        """
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        return " ".join(tokens)

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        """Apply :meth:`preprocess` to an entire pandas Series."""
        logger.info("Preprocessing text series (%d rows)…", len(series))
        return series.apply(self.preprocess)
