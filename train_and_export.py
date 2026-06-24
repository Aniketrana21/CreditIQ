"""
CreditWise — training pipeline.

Replicates the preprocessing + modeling logic from credit_wise_final.ipynb,
then exports everything the Streamlit dashboard needs:
  - all 11 fitted models (.pkl)
  - preprocessing objects: imputers, encoders, scaler (.pkl)
  - metrics tables: single-split results, CV results, tuning comparison (.json/.csv)
  - feature metadata (column order, categories) so the app can build the same
    feature vector at inference time
"""

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, GridSearchCV
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, StackingClassifier, VotingClassifier
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

MODELS_DIR = "models"
import os
os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load + clean
# ---------------------------------------------------------------------------
df = pd.read_csv("data/loan_approval_data.csv")
df = df.drop("Applicant_ID", axis=1)

before = len(df)
df = df.dropna(subset=["Loan_Approved"]).reset_index(drop=True)
print(f"Dropped {before - len(df)} rows with missing target. Remaining: {len(df)}")

# ---------------------------------------------------------------------------
# 2. Split (before any fitting, to avoid leakage)
# ---------------------------------------------------------------------------
X = df.drop(columns=["Loan_Approved"])
Y = df["Loan_Approved"].map({"No": 0, "Yes": 1})

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# ---------------------------------------------------------------------------
# 3. Impute (fit on train only)
# ---------------------------------------------------------------------------
categorical_col = X_train.select_dtypes(include=["object", "string"]).columns
numerical_col = X_train.select_dtypes(include=["number"]).columns

num_imp = SimpleImputer(strategy="mean")
X_train[numerical_col] = num_imp.fit_transform(X_train[numerical_col])
X_test[numerical_col] = num_imp.transform(X_test[numerical_col])

cat_imp = SimpleImputer(strategy="most_frequent")
X_train[categorical_col] = cat_imp.fit_transform(X_train[categorical_col])
X_test[categorical_col] = cat_imp.transform(X_test[categorical_col])

# ---------------------------------------------------------------------------
# 4. Encode
# ---------------------------------------------------------------------------
edu_map = {"Not Graduate": 0, "Graduate": 1}
X_train["Education_Level"] = X_train["Education_Level"].map(edu_map)
X_test["Education_Level"] = X_test["Education_Level"].map(edu_map)

ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
ohe.fit(X_train[ohe_cols])

train_encoded = pd.DataFrame(
    ohe.transform(X_train[ohe_cols]),
    columns=ohe.get_feature_names_out(ohe_cols),
    index=X_train.index
)
test_encoded = pd.DataFrame(
    ohe.transform(X_test[ohe_cols]),
    columns=ohe.get_feature_names_out(ohe_cols),
    index=X_test.index
)

X_train = pd.concat([X_train.drop(columns=ohe_cols), train_encoded], axis=1)
X_test = pd.concat([X_test.drop(columns=ohe_cols), test_encoded], axis=1)

final_columns = list(X_train.columns)
print("Final feature columns:", final_columns)

# ---------------------------------------------------------------------------
# 5. Scale
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 6. Train + evaluate all models (single split)
# ---------------------------------------------------------------------------
def evaluate_model(model, name, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, y_proba)
    else:
        auc = np.nan

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred),
        "Recall": recall_score(y_te, y_pred),
        "F1": f1_score(y_te, y_pred),
        "ROC_AUC": auc,
    }
    cm = confusion_matrix(y_te, y_pred).tolist()
    print(f"--- {name} --- F1={metrics['F1']:.4f} AUC={auc:.4f}")
    return model, metrics, cm

results = []
confusions = {}
all_models = {}

model_specs = [
    ("Logistic Regression", LogisticRegression()),
    ("KNN", KNeighborsClassifier(n_neighbors=5)),
    ("Naive Bayes", GaussianNB()),
    ("Decision Tree", DecisionTreeClassifier(random_state=42)),
    ("SVC", SVC(probability=True, random_state=42)),
    ("Random Forest", RandomForestClassifier(random_state=42)),
    ("Bagging", BaggingClassifier(random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
    ("AdaBoost", AdaBoostClassifier(random_state=42)),
]

for name, est in model_specs:
    model, metrics, cm = evaluate_model(est, name, X_train_scaled, Y_train, X_test_scaled, Y_test)
    results.append(metrics)
    confusions[name] = cm
    all_models[name] = model

voting_clf = VotingClassifier(estimators=[
    ("lr", LogisticRegression()),
    ("rf", RandomForestClassifier(random_state=42)),
    ("gnb", GaussianNB())
], voting="soft")
voting_model, voting_metrics, voting_cm = evaluate_model(
    voting_clf, "Voting", X_train_scaled, Y_train, X_test_scaled, Y_test
)
results.append(voting_metrics)
confusions["Voting"] = voting_cm
all_models["Voting"] = voting_model

stacking_clf = StackingClassifier(estimators=[
    ("dt", DecisionTreeClassifier(random_state=42)),
    ("knn", KNeighborsClassifier()),
    ("rf", RandomForestClassifier(random_state=42))
], final_estimator=LogisticRegression(), cv=5)
stacking_model, stacking_metrics, stacking_cm = evaluate_model(
    stacking_clf, "Stacking", X_train_scaled, Y_train, X_test_scaled, Y_test
)
results.append(stacking_metrics)
confusions["Stacking"] = stacking_cm
all_models["Stacking"] = stacking_model

results_df = pd.DataFrame(results).set_index("Model").sort_values("F1", ascending=False)
print("\n=== Single-split results ===")
print(results_df)

# ---------------------------------------------------------------------------
# 7. Cross-validation
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

cv_results = []
for name, model in all_models.items():
    scores = cross_validate(model, X_train_scaled, Y_train, cv=cv, scoring=scoring, n_jobs=-1)
    row = {"Model": name}
    for metric in scoring:
        row[f"{metric}_mean"] = scores[f"test_{metric}"].mean()
        row[f"{metric}_std"] = scores[f"test_{metric}"].std()
    cv_results.append(row)

cv_df = pd.DataFrame(cv_results).set_index("Model").sort_values("f1_mean", ascending=False)
print("\n=== Cross-validation results ===")
print(cv_df)

# ---------------------------------------------------------------------------
# 8. Hyperparameter tuning
# ---------------------------------------------------------------------------
param_grids = {
    "KNN": (KNeighborsClassifier(), {
        "n_neighbors": [3, 5, 7, 9, 11, 15],
        "weights": ["uniform", "distance"],
    }),
    "SVC": (SVC(probability=True, random_state=42), {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    }),
    "Random Forest": (RandomForestClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 3, 5],
    }),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4],
    }),
}

tuned_models = {}
tuning_summary = []

for name, (estimator, grid) in param_grids.items():
    search = GridSearchCV(estimator, grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train_scaled, Y_train)
    tuned_models[name] = search.best_estimator_
    tuning_summary.append({
        "Model": name,
        "Best Params": search.best_params_,
        "Best CV F1": search.best_score_
    })
    all_models[name] = search.best_estimator_  # replace default with tuned version

tuning_df = pd.DataFrame(tuning_summary)
print("\n=== Tuning summary ===")
print(tuning_df)

comparison_rows = []
for name in param_grids:
    default_pred_model = dict(model_specs + [("Random Forest", RandomForestClassifier(random_state=42))])
    tuned_model = tuned_models[name]
    tuned_pred = tuned_model.predict(X_test_scaled)
    comparison_rows.append({
        "Model": name,
        "Tuned F1": f1_score(Y_test, tuned_pred),
        "Tuned Accuracy": accuracy_score(Y_test, tuned_pred),
    })
comparison_df = pd.DataFrame(comparison_rows).set_index("Model")
print("\n=== Tuned model test performance ===")
print(comparison_df)

# Re-evaluate metrics for the FINAL all_models dict (tuned versions included)
final_results = []
final_confusions = {}
for name, model in all_models.items():
    y_pred = model.predict(X_test_scaled)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        auc = roc_auc_score(Y_test, y_proba)
    else:
        auc = np.nan
    final_results.append({
        "Model": name,
        "Accuracy": accuracy_score(Y_test, y_pred),
        "Precision": precision_score(Y_test, y_pred),
        "Recall": recall_score(Y_test, y_pred),
        "F1": f1_score(Y_test, y_pred),
        "ROC_AUC": auc,
    })
    final_confusions[name] = confusion_matrix(Y_test, y_pred).tolist()

final_results_df = pd.DataFrame(final_results).set_index("Model").sort_values("F1", ascending=False)
print("\n=== FINAL results (tuned models swapped in) ===")
print(final_results_df)

# ---------------------------------------------------------------------------
# 9. Export everything
# ---------------------------------------------------------------------------
joblib.dump(all_models, f"{MODELS_DIR}/all_models.pkl")
joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
joblib.dump(num_imp, f"{MODELS_DIR}/num_imputer.pkl")
joblib.dump(cat_imp, f"{MODELS_DIR}/cat_imputer.pkl")
joblib.dump(ohe, f"{MODELS_DIR}/onehot_encoder.pkl")

metadata = {
    "numerical_col": list(numerical_col),
    "categorical_col": list(categorical_col),
    "ohe_cols": ohe_cols,
    "edu_map": edu_map,
    "final_columns": final_columns,
    "raw_columns": list(X.columns),
}
with open(f"{MODELS_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

final_results_df.reset_index().to_json(f"{MODELS_DIR}/single_split_results.json", orient="records", indent=2)
cv_df.reset_index().to_json(f"{MODELS_DIR}/cv_results.json", orient="records", indent=2)
tuning_df.to_json(f"{MODELS_DIR}/tuning_summary.json", orient="records", indent=2)
comparison_df.reset_index().to_json(f"{MODELS_DIR}/tuning_comparison.json", orient="records", indent=2)

with open(f"{MODELS_DIR}/confusion_matrices.json", "w") as f:
    json.dump(final_confusions, f, indent=2)

# Per-sample test predictions for the per-model scatter visualization
sample_idx = np.arange(len(Y_test))
viz_data = {"sample_idx": sample_idx.tolist(), "y_true": Y_test.tolist(), "models": {}}
for name, model in all_models.items():
    proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
    pred = model.predict(X_test_scaled)
    viz_data["models"][name] = {
        "proba": proba.tolist() if proba is not None else None,
        "pred": pred.tolist(),
        "correct": (pred == Y_test.values).tolist(),
    }
with open(f"{MODELS_DIR}/viz_data.json", "w") as f:
    json.dump(viz_data, f)

print("\nAll models and artifacts exported to", MODELS_DIR)
print("Best model by F1:", final_results_df.index[0])
