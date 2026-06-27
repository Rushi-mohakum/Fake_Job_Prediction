"""
app.py
======
Phase 10-12 — Streamlit Web Application
Fake Job Posting Detection — Modern Dark Glassmorphism UI
"""

from __future__ import annotations
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Fake Job Detection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif !important; }

/* Dark background */
.stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }

/* Main text */
h1, h2, h3, h4, h5, h6, p, label, span { color: #c9d1d9 !important; }
.stMarkdown p { color: #8b949e !important; }

/* Inputs */
.stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 10px !important;
    color: #c9d1d9 !important;
}
.stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.15) !important;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(35,134,54,0.3) !important;
}
.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(35,134,54,0.5) !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: transparent; }
.stTabs [data-baseweb="tab"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #8b949e !important;
    padding: 0.5rem 1.2rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: #ffffff !important;
    border-color: transparent !important;
}

/* Result cards */
.result-fake {
    background: linear-gradient(135deg, rgba(248,81,73,0.15), rgba(248,81,73,0.05));
    border: 2px solid #f85149;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: pulse-red 2s infinite;
}
.result-real {
    background: linear-gradient(135deg, rgba(57,211,83,0.15), rgba(57,211,83,0.05));
    border: 2px solid #39d353;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-red {
    0%,100% { box-shadow: 0 0 20px rgba(248,81,73,0.3); }
    50%      { box-shadow: 0 0 40px rgba(248,81,73,0.6); }
}
@keyframes pulse-green {
    0%,100% { box-shadow: 0 0 20px rgba(57,211,83,0.3); }
    50%      { box-shadow: 0 0 40px rgba(57,211,83,0.6); }
}
.result-title { font-size: 2.2rem; font-weight: 800; margin-bottom: 0.5rem; }
.result-fake .result-title  { color: #f85149 !important; }
.result-real .result-title  { color: #39d353 !important; }
.result-subtitle { font-size: 1rem; color: #8b949e !important; }

/* Glass card */
.glass-card {
    background: rgba(22,27,34,0.8);
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
}

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0d1117, #161b22);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(88,166,255,0.05) 0%, transparent 60%);
    animation: rotate 20s linear infinite;
}
@keyframes rotate { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }
.hero h1 { font-size: 2.4rem !important; font-weight: 800 !important; color: #58a6ff !important; margin:0 !important; }
.hero p  { color: #8b949e !important; font-size: 1.05rem !important; margin-top: 0.5rem !important; }

/* Divider */
hr { border-color: #30363d !important; margin: 1.5rem 0; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Lazy load predictor ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model artefacts…")
def get_predictor():
    try:
        from src.predict import JobFraudPredictor
        p = JobFraudPredictor()
        p.load_model()
        return p, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def load_metrics():
    try:
        from src.utils import METRICS_PATH, load_model as lm
        return lm(METRICS_PATH)
    except Exception:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Fake Job Detection")
    st.markdown("---")

    st.markdown("### 📋 Project Info")
    st.markdown("""
    **Title:** Fake Job Posting Detection  
    **Course:** B.Tech AI & Data Science  
    **Phase:** Final Year Project  
    """)
    st.markdown("---")

    st.markdown("### 🤖 Model Info")
    metrics = load_metrics()
    if metrics:
        best = max(metrics, key=lambda k: metrics[k].get("F1", 0))
        st.success(f"**Best Model:** {best}")
        m = metrics[best]
        st.metric("Accuracy", f"{m.get('Accuracy', 0):.3f}")
        st.metric("F1 Score",  f"{m.get('F1', 0):.3f}")
        st.metric("ROC-AUC",   f"{m.get('ROC-AUC', 0):.3f}")
    else:
        st.warning("Model not trained yet.\nRun: `python src/train.py`")

    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    st.markdown("""
    **Source:** Kaggle — EMSI Job Postings  
    **Records:** ~17,880 job postings  
    **Fake rate:** ~4.8%  
    **Features:** 18 columns  
    """)
    st.markdown("---")
    st.markdown(
        "<center><small style='color:#484f58'>Built with ❤️ using Streamlit</small></center>",
        unsafe_allow_html=True,
    )

# ── Navigation tabs ───────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠  Predict", "📊  Evaluation Dashboard", "📈  Feature Importance", "ℹ️  About"
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div class="hero">
        <h1>🔍 Fake Job Posting Detector</h1>
        <p>AI-powered detection using NLP + Machine Learning — enter job details below</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("predict_form", clear_on_submit=False):
        col1, col2 = st.columns([3, 2])

        with col1:
            st.markdown("#### 📝 Job Content")
            title = st.text_input("Job Title *", placeholder="e.g. Senior Software Engineer")
            description = st.text_area(
                "Job Description *", height=130,
                placeholder="Describe the role, responsibilities, and company culture…"
            )
            requirements = st.text_area(
                "Requirements", height=100,
                placeholder="Skills, experience, and qualifications required…"
            )
            company_profile = st.text_area(
                "Company Profile", height=80,
                placeholder="Brief description of the hiring company…"
            )
            benefits = st.text_area(
                "Benefits", height=70,
                placeholder="Health insurance, 401k, remote work options…"
            )

        with col2:
            st.markdown("#### 🏢 Job Details")
            employment_type = st.selectbox(
                "Employment Type",
                ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"]
            )
            required_experience = st.selectbox(
                "Required Experience",
                ["", "Entry level", "Mid-Senior level", "Director",
                 "Executive", "Internship", "Associate", "Not Applicable"]
            )
            required_education = st.selectbox(
                "Required Education",
                ["", "Bachelor's Degree", "Master's Degree", "Doctorate",
                 "High School or equivalent", "Some College(s)", "Vocational",
                 "Professional", "Certification", "Some High School Coursework",
                 "Unspecified"]
            )
            industry = st.text_input("Industry", placeholder="e.g. Computer Software")
            function  = st.text_input("Function",  placeholder="e.g. Engineering")
            location  = st.text_input("Location",  placeholder="e.g. San Francisco, CA")

            st.markdown("#### ⚙️ Flags")
            telecommuting    = st.checkbox("Telecommuting / Remote")
            has_company_logo = st.checkbox("Has Company Logo")
            has_questions    = st.checkbox("Has Screening Questions")

        st.markdown("---")
        col_btn1, col_btn2, _ = st.columns([1, 1, 4])
        submitted = col_btn1.form_submit_button("🔍 Predict", use_container_width=True)
        cleared   = col_btn2.form_submit_button("🗑️ Clear",   use_container_width=True)

    # ── Prediction output ──────────────────────────────────────────────────
    if submitted and title:
        predictor, err = get_predictor()

        if err or predictor is None:
            st.error(f"⚠️ Model not found. Please run `python src/train.py` first.\n\n`{err}`")
        else:
            job_data = {
                "title": title,
                "company_profile": company_profile,
                "description": description,
                "requirements": requirements,
                "benefits": benefits,
                "employment_type": employment_type,
                "required_experience": required_experience,
                "required_education": required_education,
                "industry": industry,
                "function": function,
                "location": location,
                "telecommuting": int(telecommuting),
                "has_company_logo": int(has_company_logo),
                "has_questions": int(has_questions),
            }

            with st.spinner("Analysing job posting…"):
                result = predictor.predict_with_shap(job_data, top_n=10)

            prediction = result["prediction"]
            probs      = result["probabilities"]
            shap_feats = result["shap_features"]
            is_fake    = prediction == "Fake Job"

            st.markdown("---")
            # Result card
            card_cls = "result-fake" if is_fake else "result-real"
            icon     = "🚨" if is_fake else "✅"
            st.markdown(f"""
            <div class="{card_cls}">
                <div class="result-title">{icon} {prediction}</div>
                <div class="result-subtitle">
                    Confidence: <strong>{max(probs.values()):.1%}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            r1, r2 = st.columns(2)

            # Gauge chart
            with r1:
                fake_pct = probs["Fake Job"] * 100
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=fake_pct,
                    title={"text": "Fraud Probability (%)", "font": {"color": "#c9d1d9", "size": 14}},
                    number={"suffix": "%", "font": {"color": "#c9d1d9", "size": 28}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#c9d1d9"},
                        "bar": {"color": "#f85149" if is_fake else "#39d353"},
                        "bgcolor": "#161b22",
                        "bordercolor": "#30363d",
                        "steps": [
                            {"range": [0, 30],  "color": "rgba(57,211,83,0.15)"},
                            {"range": [30, 60], "color": "rgba(227,179,65,0.15)"},
                            {"range": [60, 100],"color": "rgba(248,81,73,0.15)"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 2},
                            "thickness": 0.8,
                            "value": 50,
                        },
                    },
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", height=280, margin=dict(t=40, b=10, l=30, r=30)
                )
                st.plotly_chart(fig, use_container_width=True)

            # Probability bar
            with r2:
                fig2 = go.Figure(go.Bar(
                    x=["Real Job", "Fake Job"],
                    y=[probs["Real Job"], probs["Fake Job"]],
                    marker_color=["#39d353", "#f85149"],
                    text=[f"{v:.1%}" for v in [probs["Real Job"], probs["Fake Job"]]],
                    textposition="outside",
                    textfont=dict(color="#c9d1d9"),
                ))
                fig2.update_layout(
                    title=dict(text="Class Probabilities", font=dict(color="#c9d1d9", size=14)),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", yaxis=dict(range=[0, 1.1], gridcolor="#21262d"),
                    xaxis=dict(gridcolor="#21262d"),
                    height=280, margin=dict(t=50, b=30, l=10, r=10),
                )
                st.plotly_chart(fig2, use_container_width=True)

            # SHAP features
            if shap_feats:
                st.markdown("#### 🧠 Top Features Influencing Prediction")
                feat_names = [f[0] for f in shap_feats]
                feat_vals  = [f[1] for f in shap_feats]
                colors = ["#f85149" if v > 0 else "#39d353" for v in feat_vals]
                fig3 = go.Figure(go.Bar(
                    x=feat_vals, y=feat_names, orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.4f}" for v in feat_vals],
                    textposition="outside", textfont=dict(color="#c9d1d9"),
                ))
                fig3.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", height=380,
                    xaxis=dict(title="SHAP Value", gridcolor="#21262d"),
                    yaxis=dict(autorange="reversed", gridcolor="#21262d"),
                    margin=dict(l=10, r=60, t=20, b=40),
                )
                st.plotly_chart(fig3, use_container_width=True)
                st.caption("🔴 Red = pushes toward Fake Job | 🟢 Green = pushes toward Real Job")

            # Feature summary card
            st.markdown("#### 📋 Input Summary")
            summary_cols = st.columns(4)
            flags = [
                ("📌 Telecommuting", telecommuting),
                ("🖼️ Company Logo",  has_company_logo),
                ("❓ Has Questions", has_questions),
                ("🏭 Industry Set",  bool(industry)),
            ]
            for col, (label, val) in zip(summary_cols, flags):
                col.metric(label, "✅ Yes" if val else "❌ No")

    elif submitted:
        st.warning("⚠️ Please enter at least a Job Title to proceed.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — EVALUATION DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📊 Evaluation Dashboard")
    metrics = load_metrics()

    if not metrics:
        st.info("No model metrics found. Train the model first: `python src/train.py`")
    else:
        # Accuracy comparison
        names  = list(metrics.keys())
        accs   = [metrics[n].get("Accuracy", 0) for n in names]
        f1s    = [metrics[n].get("F1",       0) for n in names]
        precs  = [metrics[n].get("Precision",0) for n in names]
        recs   = [metrics[n].get("Recall",   0) for n in names]
        aucs   = [metrics[n].get("ROC-AUC",  0) for n in names]

        st.markdown("### 🏆 Model Comparison")
        fig = go.Figure()
        for metric, vals, color in [
            ("Accuracy",  accs,  "#58a6ff"),
            ("F1 Score",  f1s,   "#39d353"),
            ("Precision", precs, "#e3b341"),
            ("Recall",    recs,  "#f0883e"),
            ("ROC-AUC",   aucs,  "#c084fc"),
        ]:
            fig.add_trace(go.Bar(name=metric, x=names, y=vals, marker_color=color))
        fig.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(tickangle=-25, gridcolor="#21262d"),
            yaxis=dict(range=[0, 1.05], gridcolor="#21262d"),
            height=420, margin=dict(t=20, b=80),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Metrics table
        st.markdown("### 📋 Metrics Table")
        df_m = pd.DataFrame(metrics).T.round(4).sort_values("F1", ascending=False)
        st.dataframe(
            df_m.style
                .background_gradient(cmap="RdYlGn", vmin=0, vmax=1)
                .format("{:.4f}"),
            use_container_width=True,
        )

        # Static plot images
        fig_dir = PROJECT_ROOT / "notebooks" / "figures"
        img_col1, img_col2 = st.columns(2)
        for img_path, col, title in [
            (fig_dir / "roc_curve.png",        img_col1, "ROC Curve"),
            (fig_dir / "pr_curve.png",         img_col2, "Precision-Recall Curve"),
        ]:
            if img_path.exists():
                col.markdown(f"### {title}")
                col.image(str(img_path), use_column_width=True)

        cm_path = list(fig_dir.glob("cm_*.png"))
        if cm_path:
            st.markdown("### Confusion Matrix — Best Model")
            best_name = max(metrics, key=lambda k: metrics[k].get("F1", 0))
            safe_name = best_name.replace(" ", "_")
            best_cm   = fig_dir / f"cm_{safe_name}.png"
            if best_cm.exists():
                _, c2, _ = st.columns([1, 2, 1])
                c2.image(str(best_cm), use_column_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 📈 Feature Importance")
    fig_dir = PROJECT_ROOT / "notebooks" / "figures"
    fi_path = fig_dir / "feature_importance.png"
    mc_path = fig_dir / "model_comparison.png"

    if fi_path.exists():
        st.markdown("### Top Predictive Features")
        st.image(str(fi_path), use_column_width=True)
        st.caption("Features sorted by absolute importance. TF-IDF n-grams drive most of the signal.")
    else:
        st.info("Feature importance plot not yet generated. Run `python src/train.py`.")

    if mc_path.exists():
        st.markdown("### Full Model Comparison Chart")
        st.image(str(mc_path), use_column_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — ABOUT
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## ℹ️ About This Project")
    st.markdown("""
    <div class="glass-card">
        <h3>🎯 Project Overview</h3>
        <p>
        This project uses <strong>Natural Language Processing (NLP)</strong> and
        <strong>Machine Learning</strong> to automatically detect fraudulent job postings.
        Given the rise of online job scams, this tool helps job-seekers verify the
        authenticity of postings before applying.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="glass-card">
            <h4>🔬 Methodology</h4>
            <ul>
                <li>Text features merged into <code>combined_text</code></li>
                <li>NLP: lowercase → HTML strip → URL/number removal → lemmatization</li>
                <li>TF-IDF (10K features, bigrams)</li>
                <li>One-Hot Encoding for categoricals</li>
                <li>SMOTE for class imbalance</li>
                <li>8 classifiers compared</li>
                <li>RandomizedSearchCV hyperparameter tuning</li>
                <li>SHAP for explainability</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="glass-card">
            <h4>📦 Tech Stack</h4>
            <ul>
                <li><strong>Language:</strong> Python 3.12+</li>
                <li><strong>ML:</strong> scikit-learn, XGBoost, LightGBM</li>
                <li><strong>NLP:</strong> NLTK, TF-IDF</li>
                <li><strong>Imbalance:</strong> imbalanced-learn (SMOTE)</li>
                <li><strong>Explainability:</strong> SHAP</li>
                <li><strong>Visualisation:</strong> Plotly, Matplotlib, Seaborn</li>
                <li><strong>App:</strong> Streamlit</li>
                <li><strong>Persistence:</strong> Joblib</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
        <h4>🚀 Future Scope</h4>
        <ul>
            <li>BERT / RoBERTa fine-tuning for richer text representations</li>
            <li>Real-time job board scraping + API integration</li>
            <li>Browser extension for in-page detection</li>
            <li>Multi-language support</li>
            <li>Active learning pipeline for continuous model improvement</li>
            <li>Company name verification against public business registries</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
