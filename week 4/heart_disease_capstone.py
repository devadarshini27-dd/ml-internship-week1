"""
Week 4 - Capstone Project: Heart Disease Prediction
Full ML pipeline: cleaning -> scaling -> training -> evaluation -> tuning -> saving.

Covers the project workflow:
  - Data cleaning + feature scaling
  - Logistic Regression and Decision Tree
  - Accuracy, precision, recall (+ F1)
  - Confusion matrix and ROC curve
and the Practice Set:
  - cross_val_score, GridSearchCV for SVM, joblib save / load / predict

Needs heart.csv (Kaggle "Heart Disease UCI", target: 1 = heart disease, 0 = none)
in the same folder.   Run:  python heart_disease_capstone.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plot windows to pop up
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, roc_auc_score, classification_report)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
RANDOM_STATE = 42

# ===============================================================
# 1. Load + explore
# ===============================================================
df = pd.read_csv("heart.csv")
print("=" * 60)
print("1. DATA")
print("=" * 60)
print("Shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Class balance (0 = healthy, 1 = heart disease):")
print(df["target"].value_counts().to_string(), "\n")

# ===============================================================
# 2. Data cleaning
# ===============================================================
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(df)} duplicate row(s). Rows now: {len(df)}")

# Categorical-coded columns (numbers that are really categories) vs real numbers
categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]

X = df.drop(columns=["target"])
y = df["target"]

# Plots: class balance + correlation heatmap
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.countplot(x="target", data=df, ax=ax[0], hue="target", palette="Set2", legend=False)
ax[0].set_title("Class balance (0 = healthy, 1 = heart disease)")
sns.heatmap(df.corr(), annot=True, fmt=".1f", cmap="coolwarm", ax=ax[1],
            annot_kws={"size": 7}, cbar=False)
ax[1].set_title("Correlation heatmap")
plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150)
plt.close()

# ===============================================================
# 3. Feature scaling + encoding (inside a pipeline, so no data leakage)
# ===============================================================
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape}  Test: {X_test.shape}\n")

# ===============================================================
# 4. Train models: Logistic Regression + Decision Tree
# ===============================================================
models = {
    "Logistic Regression": Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Decision Tree": Pipeline([
        ("prep", preprocess),
        ("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
    ]),
}

# ===============================================================
# 5. Evaluate: accuracy, precision, recall, confusion matrix, ROC
# ===============================================================
print("=" * 60)
print("2. EVALUATION (on the held-out test set)")
print("=" * 60)
rows = []
fitted = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, proba),
    })
results = pd.DataFrame(rows).set_index("Model").round(4)
print(results, "\n")
results.to_csv("model_results.csv")

best_name = results["ROC AUC"].idxmax()
print(f"Best model by ROC AUC: {best_name}\n")
print(f"Classification report - {best_name}:")
print(classification_report(y_test, fitted[best_name].predict(X_test),
                            target_names=["No disease", "Disease"]))

# Confusion matrices (both models side by side)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, pipe) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_test, pipe.predict(X_test))
    ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
    print(f"{name} confusion matrix [[TN FP] [FN TP]]:\n{cm}")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# ROC curves
plt.figure(figsize=(6.5, 5.5))
for name, pipe in fitted.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.2f})")
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curve - Heart Disease Prediction")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

# Which features matter most? (Logistic Regression coefficients)
lr = fitted["Logistic Regression"]
feat_names = lr.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=feat_names)
top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:10]
plt.figure(figsize=(7, 5))
top.sort_values().plot(kind="barh", color=["tab:red" if v > 0 else "tab:blue" for v in top.sort_values()])
plt.title("Top 10 features (Logistic Regression coefficients)\nred = raises risk, blue = lowers risk")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

# ===============================================================
# 6. Practice Q1: cross_val_score (5-fold, on the whole dataset)
# ===============================================================
print("\n" + "=" * 60)
print("3. CROSS-VALIDATION (5-fold, accuracy)")
print("=" * 60)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for name, pipe in models.items():
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    print(f"{name:20s} scores: {scores.round(3)}  mean = {scores.mean():.4f} (+/- {scores.std():.4f})")

# ===============================================================
# 7. Practice Q2: GridSearchCV for SVM
# ===============================================================
print("\n" + "=" * 60)
print("4. GRIDSEARCHCV - SVM")
print("=" * 60)
svm_pipe = Pipeline([("prep", preprocess),
                     ("clf", SVC(random_state=RANDOM_STATE))])
param_grid = {
    "clf__C": [0.1, 1, 10, 100],
    "clf__kernel": ["linear", "rbf"],
    "clf__gamma": ["scale", 0.01, 0.1],
}
grid = GridSearchCV(svm_pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)
print("Best parameters :", grid.best_params_)
print(f"Best CV accuracy: {grid.best_score_:.4f}")
svm_best = grid.best_estimator_
svm_pred = svm_best.predict(X_test)
svm_scores = svm_best.decision_function(X_test)   # higher = more likely disease
print(f"Test accuracy   : {accuracy_score(y_test, svm_pred):.4f}")
print(f"Test precision  : {precision_score(y_test, svm_pred):.4f}")
print(f"Test recall     : {recall_score(y_test, svm_pred):.4f}")
print(f"Test ROC AUC    : {roc_auc_score(y_test, svm_scores):.4f}")

# ===============================================================
# 8. Practice Q3 + Q4: save model with joblib, load it, predict new data
# ===============================================================
print("\n" + "=" * 60)
print("5. SAVE / LOAD MODEL (joblib)")
print("=" * 60)
joblib.dump(fitted["Logistic Regression"], "heart_model.joblib")
print("Saved: heart_model.joblib (preprocessing + model in one file)")

loaded = joblib.load("heart_model.joblib")
new_patients = pd.DataFrame([
    # age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal
    [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],
    [57, 0, 0, 140, 241, 0, 1, 123, 1, 0.2, 1, 0, 3],
], columns=X.columns)
probs = loaded.predict_proba(new_patients)[:, 1]
for i, p in enumerate(probs, 1):
    label = "Heart disease likely" if p >= 0.5 else "Heart disease unlikely"
    print(f"New patient {i}: probability of heart disease = {p:.2f} -> {label}")
print("\nNOTE: this is a learning project, not a medical tool.")
