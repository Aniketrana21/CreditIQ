# CreditIQ — Loan Approval Intelligence

An ML-powered loan approval system built for **SecureTrust Bank's** internal underwriting workflow. CreditWise predicts whether a loan application should be approved, and benchmarks eleven classification models against each other so the decision behind every prediction is transparent rather than a black box.

**[🔗 Live demo](https://creditiq-2026-latest.streamlit.app/)** · **[📓 Original analysis notebook](notebook/credit_wise_final.ipynb)**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B)

---

## What it does

- **Predict tab** — fill in an applicant's profile (income, credit score, DTI ratio, employment, etc.) and get an instant approve/reject call with a confidence gauge, from any of the 11 trained models.
- **Model Insights tab** — compare all 11 models on accuracy, precision, recall, F1, and ROC-AUC; inspect 5-fold cross-validation stability; see the effect of hyperparameter tuning; explore confusion matrices and per-applicant prediction confidence.

## The problem

SecureTrust Bank's loan officers were manually reviewing every application — slow, inconsistent, and prone to two failure modes: rejecting good applicants and approving high-risk ones. CreditWise gives officers a fast, data-driven first pass that they can review alongside full documentation, not a replacement for human judgment.

## Modeling approach

The full analysis — leakage-safe preprocessing, EDA, and model comparison — lives in [`notebook/credit_wise_final.ipynb`](notebook/credit_wise_final.ipynb). Highlights:

- **No leakage**: train/test split happens first; imputers, encoders, and the scaler are all fit on training data only.
- **11 models compared**: Logistic Regression, KNN, Naive Bayes, Decision Tree, SVC, Random Forest, Bagging, Gradient Boosting, AdaBoost, Voting, and Stacking ensembles.
- **5-fold stratified cross-validation** to avoid drawing conclusions from one lucky train/test split.
- **GridSearchCV tuning** on the models most likely to benefit (KNN, SVC, Random Forest, Gradient Boosting).

### Results (held-out test set)

| Model | F1 | ROC-AUC | Accuracy |
|---|---|---|---|
| Gradient Boosting (tuned) | 0.944 | 0.989 | 0.963 |
| Stacking | 0.934 | 0.984 | 0.958 |
| Bagging | 0.926 | 0.975 | 0.953 |
| Decision Tree | 0.926 | 0.947 | 0.953 |
| AdaBoost | 0.913 | 0.985 | 0.942 |

Full table for all 11 models is in the **Model Insights** tab of the app.

## Tech stack

- **scikit-learn** — preprocessing pipeline, model training, GridSearchCV
- **Streamlit** — interactive dashboard
- **Plotly** — charts and the approval-probability gauge
- **pandas / numpy / joblib** — data handling and model persistence

## Project structure

```
.
├── app.py                  # Streamlit dashboard (Predict + Model Insights)
├── train_and_export.py     # Reproducible training pipeline → exports models/*.pkl
├── requirements.txt
├── data/
│   └── loan_approval_data.csv
├── models/                 # Trained models + preprocessing artifacts (generated)
└── notebook/
    └── credit_wise_final.ipynb   # Original exploratory analysis
```

## Running locally

```bash
git clone https://github.com/<your-username>/creditwise.git
cd creditwise
pip install -r requirements.txt

# (optional) retrain and regenerate everything in models/
python train_and_export.py

streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Deploying

This repo is ready for [Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repo to GitHub.
2. On Streamlit Cloud, create a new app pointing at this repo, branch `main`, main file `app.py`.
3. Deploy — `requirements.txt` is picked up automatically.

## Disclaimer

This is a portfolio/educational project using synthetic loan application data. It is not a production credit-risk system and should not be used to make real lending decisions.

---

Built by [Aniket](https://github.com/<your-username>) · part of an ongoing series of ML/full-stack portfolio projects.
