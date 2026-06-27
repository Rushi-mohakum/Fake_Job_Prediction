# 🔍 Fake Job Posting Detection

> **Final Year B.Tech Project — AI & Data Science**  
> End-to-end Machine Learning system to detect fraudulent job postings using NLP and ensemble classifiers.

---

## 📌 Project Overview

Online job scams cost job-seekers millions every year. This project builds an intelligent pipeline that analyses the textual and structural features of a job posting and predicts — with high confidence — whether it is **genuine** or **fraudulent**.

Key highlights:
- 8 classifiers trained and compared (Logistic Regression, Naive Bayes, Decision Tree, Random Forest, Gradient Boosting, SVM, XGBoost, LightGBM)
- Full NLP pipeline: HTML stripping → URL removal → stopwords → lemmatization
- TF-IDF (10,000 features, bigrams) + One-Hot Encoding + numerical scaling
- SMOTE oversampling to handle the 20:1 class imbalance
- Hyperparameter tuning via `RandomizedSearchCV`
- SHAP explainability for every prediction
- Professional Streamlit web app with dark glassmorphism UI

---

## 📂 Project Structure

```
Fake_Job_Detection/
│
├── data/
│   └── fake_job_postings.csv          ← Download from Kaggle
│
├── notebooks/
│   ├── EDA.ipynb                      ← Exploratory Data Analysis
│   └── figures/                       ← Auto-generated plots
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py                  ← DataCleaner + NLPPreprocessor
│   ├── feature_engineering.py         ← FeatureEngineer (TF-IDF + OHE + Scaler)
│   ├── train.py                       ← ModelTrainer (all phases)
│   ├── predict.py                     ← JobFraudPredictor
│   └── utils.py                       ← Model I/O + plotting helpers
│
├── models/
│   ├── model.pkl                      ← Saved best model
│   ├── vectorizer.pkl                 ← Saved FeatureEngineer
│   ├── label_encoder.pkl              ← Placeholder (binary task)
│   └── metrics.pkl                    ← Evaluation metrics dict
│
├── app.py                             ← Streamlit web application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — Real or Fake Job Postings](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) |
| **Records** | 17,880 job postings |
| **Target** | `fraudulent` (0 = Real, 1 = Fake) |
| **Class ratio** | ~95.2% Real / 4.8% Fake |
| **Key features** | title, description, requirements, benefits, company_profile, employment_type, required_experience, required_education, industry, function, telecommuting, has_company_logo, has_questions |

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/fake-job-detection.git
cd fake-job-detection
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# OR
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download `fake_job_postings.csv` from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and place it at:
```
data/fake_job_postings.csv
```

---

## 🚀 Usage

### Step 1 — Run EDA Notebook
```bash
cd notebooks
jupyter notebook EDA.ipynb
```

### Step 2 — Train the Model
```bash
python src/train.py
```
This will:
- Clean and preprocess the data
- Apply SMOTE oversampling
- Train 8 classifiers
- Print a comparison table
- Tune the best model with `RandomizedSearchCV`
- Save `models/model.pkl`, `models/vectorizer.pkl`, `models/metrics.pkl`
- Save evaluation plots to `notebooks/figures/`

### Step 3 — Test Prediction (CLI)
```bash
python src/predict.py
```

### Step 4 — Launch the Web App
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📋 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
nltk>=3.8.0
joblib>=1.3.0
imbalanced-learn>=0.11.0
streamlit>=1.28.0
shap>=0.43.0
plotly>=5.17.0
wordcloud>=1.9.0
xgboost>=2.0.0
lightgbm>=4.0.0
notebook>=7.0.0
```

---

## 🧠 Methodology

```
Raw CSV
  │
  ▼
DataCleaner          ── fill NaN │ remove duplicates │ merge text columns
  │
  ▼
NLPPreprocessor      ── lowercase │ HTML/URL strip │ punctuation removal
                                  │ tokenize │ stopwords │ lemmatize
  │
  ▼
FeatureEngineer      ── TF-IDF (10K, bigrams) + One-Hot Encoding + StandardScaler
  │
  ▼
Train/Test Split (80/20, stratified)
  │
  ▼
SMOTE (training set only)
  │
  ▼
Train 8 classifiers → Evaluate → Select best (F1) → RandomizedSearchCV
  │
  ▼
Save model.pkl │ vectorizer.pkl │ metrics.pkl
  │
  ▼
Streamlit App  ──  Predict + SHAP + Evaluation Dashboard
```

---

## 📈 Results

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | — | — | — |
| Complement NB | — | — | — |
| Decision Tree | — | — | — |
| Random Forest | — | — | — |
| Gradient Boosting | — | — | — |
| Linear SVM | — | — | — |
| XGBoost | — | — | — |
| LightGBM | — | — | — |

> ⚠️ Run `python src/train.py` to fill in your actual results.

---

## 🔭 Future Scope

- [ ] Fine-tune **BERT / RoBERTa** for richer contextual embeddings
- [ ] Real-time job board scraping + REST API
- [ ] Browser extension for in-page detection
- [ ] Multi-language support
- [ ] Active learning pipeline for continuous improvement
- [ ] Company name verification against business registries

---

## 📄 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- Dataset by [EMSI / Shivam Bansal on Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- Built for B.Tech Final Year Project — AI & Data Science
