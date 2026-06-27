"""
utils.py
========
Shared helper utilities:
  * Model persistence (save / load via joblib)
  * Evaluation plotting helpers (ROC, PR, Confusion Matrix, Feature Importance)
  * Metrics pretty-printing
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend safe for CI / Streamlit
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METRICS_PATH = MODELS_DIR / "metrics.pkl"

# ---------------------------------------------------------------------------
# Aesthetic defaults
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9",
        "text.color": "#c9d1d9",
        "grid.color": "#21262d",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    }
)

ACCENT_GREEN = "#39d353"
ACCENT_RED = "#f85149"
ACCENT_BLUE = "#58a6ff"
ACCENT_ORANGE = "#e3b341"


# ===========================================================================
# Persistence helpers
# ===========================================================================

def save_model(obj: Any, path: Path | str) -> None:
    """Persist any Python object to disk using joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved → %s", path)


def load_model(path: Path | str) -> Any:
    """Load a joblib-serialised object from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artefact not found: {path}")
    obj = joblib.load(path)
    logger.info("Loaded ← %s", path)
    return obj


def save_artifacts(model: Any, vectorizer: Any, label_encoder: Any, metrics: dict | None = None) -> None:
    """
    Save all three primary model artefacts (and optionally metrics) to ``models/``.

    Parameters
    ----------
    model         : trained estimator
    vectorizer    : fitted TF-IDF vectorizer
    label_encoder : fitted LabelEncoder / OHE transformer
    metrics       : optional dict of evaluation metrics to persist
    """
    save_model(model, MODEL_PATH)
    save_model(vectorizer, VECTORIZER_PATH)
    save_model(label_encoder, LABEL_ENCODER_PATH)
    if metrics is not None:
        save_model(metrics, METRICS_PATH)
    logger.info("All artefacts saved to %s", MODELS_DIR)


def load_artifacts() -> tuple[Any, Any, Any]:
    """
    Load model, vectorizer, and label encoder from ``models/``.

    Returns
    -------
    (model, vectorizer, label_encoder)
    """
    model = load_model(MODEL_PATH)
    vectorizer = load_model(VECTORIZER_PATH)
    label_encoder = load_model(LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder


# ===========================================================================
# Metrics helpers
# ===========================================================================

def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Print a nicely formatted classification report."""
    print("\n" + "=" * 55)
    print("CLASSIFICATION REPORT")
    print("=" * 55)
    print(classification_report(y_true, y_pred, target_names=["Real Job", "Fake Job"]))


# ===========================================================================
# Plotting helpers
# ===========================================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """
    Plot and optionally save a styled confusion matrix.

    Returns
    -------
    matplotlib.figure.Figure
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="RdYlGn",
        xticklabels=["Real Job", "Fake Job"],
        yticklabels=["Real Job", "Fake Job"],
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title, pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved → %s", save_path)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """
    Plot ROC curve with AUC annotation.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=ACCENT_GREEN, lw=2, label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color=ACCENT_RED, lw=1.5, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT_GREEN)
    ax.set_title("ROC Curve", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", framealpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """
    Plot Precision-Recall curve with Average Precision annotation.

    Returns
    -------
    matplotlib.figure.Figure
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color=ACCENT_BLUE, lw=2, label=f"{model_name} (AP = {ap:.4f})")
    ax.fill_between(recall, precision, alpha=0.15, color=ACCENT_BLUE)
    ax.set_title("Precision–Recall Curve", pad=12)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right", framealpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_model_comparison(
    results: dict[str, dict[str, float]],
    save_path: Path | str | None = None,
) -> plt.Figure:
    """
    Plot a grouped bar chart comparing all trained models.

    Parameters
    ----------
    results : dict
        ``{ model_name: { "Accuracy": float, "F1": float, ... } }``

    Returns
    -------
    matplotlib.figure.Figure
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    model_names = list(results.keys())
    x = np.arange(len(model_names))
    width = 0.15
    colors = [ACCENT_GREEN, ACCENT_BLUE, ACCENT_ORANGE, "#c084fc", ACCENT_RED]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [results[m].get(metric, 0) for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=metric, color=color, alpha=0.85)

    ax.set_title("Model Performance Comparison", pad=14)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(model_names, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", framealpha=0.3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    top_n: int = 20,
    title: str = "Top Feature Importances",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """
    Horizontal bar chart of top-N feature importances.

    Returns
    -------
    matplotlib.figure.Figure
    """
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(
        np.array(feature_names)[idx],
        importances[idx],
        color=ACCENT_BLUE,
        alpha=0.85,
    )
    ax.set_title(title, pad=12)
    ax.set_xlabel("Importance Score")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
