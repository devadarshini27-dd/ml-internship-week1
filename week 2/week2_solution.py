"""
Week 2 - Supervised Learning (Regression & Classification)
Covers: Assignment 1 (Linear Regression, housing), Assignment 2 (Logistic
Regression, Titanic), Mini Project 2 (House Price Prediction) and the Practice Set.

Files needed in the same folder:
  - house_prices.csv      Kaggle "House Prices" train.csv, renamed (has SalePrice)
                          (if missing, california_housing.csv is used instead)
  - titanic_cleaned.csv   the cleaned file made in Week 1

Run:  python week2_solution.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plot windows to pop up
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay)

# ===============================================================
# PART A - Housing: Linear Regression  (Assignment 1 + Mini Project 2)
# ===============================================================
print("=" * 60)
print("PART A: House Price Prediction (Linear Regression)")
print("=" * 60)

if os.path.exists("house_prices.csv"):
    houses = pd.read_csv("house_prices.csv")
else:
    houses = pd.read_csv("california_housing.csv")

target = "SalePrice" if "SalePrice" in houses.columns else "median_house_value"
print("Dataset shape:", houses.shape, "| target column:", target)

# Keep numeric columns only (simple, beginner-friendly); drop Id if present
X = houses.select_dtypes(include="number").drop(columns=[target, "Id"], errors="ignore")
y = houses[target]
print("Number of features used:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Pipeline: fill missing values with median, then fit Linear Regression
lin_model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
lin_model.fit(X_train, y_train)
y_pred = lin_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"MSE  : {mse:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R^2  : {r2:.4f}")

# Predict prices for the first 5 test houses
comparison = pd.DataFrame({"Actual": y_test.values[:5], "Predicted": y_pred[:5].round(0)})
print("\nSample predictions:\n", comparison)

# Plot predicted vs actual
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color="steelblue", edgecolor="k", linewidth=0.3)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Predicted vs Actual House Prices (R² = {r2:.2f})")
plt.legend()
plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=150)
plt.close()

# ===============================================================
# PART B - Titanic: Classification  (Assignment 2 + Practice Set)
# ===============================================================
print("\n" + "=" * 60)
print("PART B: Titanic Survival (Classification)")
print("=" * 60)

titanic = pd.read_csv("titanic_cleaned.csv")
Xt = titanic.drop(columns=["Survived"])
yt = titanic["Survived"]
Xt_train, Xt_test, yt_train, yt_test = train_test_split(
    Xt, yt, test_size=0.2, random_state=42, stratify=yt
)

# --- Practice Q1 + Assignment 2: Logistic Regression ---
log_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
log_model.fit(Xt_train, yt_train)
log_pred = log_model.predict(Xt_test)
print(f"\nLogistic Regression accuracy: {accuracy_score(yt_test, log_pred):.4f}")

# --- Practice Q2: Confusion matrix ---
cm = confusion_matrix(yt_test, log_pred)
print("Confusion matrix (rows = actual, cols = predicted):\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Died", "Survived"]).plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

# --- Practice Q3: Decision Tree vs KNN ---
tree = DecisionTreeClassifier(random_state=42).fit(Xt_train, yt_train)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Xt_train, yt_train)
tree_acc = accuracy_score(yt_test, tree.predict(Xt_test))
knn_acc = accuracy_score(yt_test, knn.predict(Xt_test))
print(f"\nDecisionTree accuracy (no depth limit): {tree_acc:.4f}")
print(f"KNN (k=5) accuracy                     : {knn_acc:.4f}")

# --- Practice Q4: Tune max_depth of the Decision Tree ---
depths = range(1, 16)
train_scores, test_scores = [], []
for d in depths:
    t = DecisionTreeClassifier(max_depth=d, random_state=42).fit(Xt_train, yt_train)
    train_scores.append(t.score(Xt_train, yt_train))
    test_scores.append(t.score(Xt_test, yt_test))

print("\nmax_depth tuning (train acc / test acc):")
for d, tr, te in zip(depths, train_scores, test_scores):
    print(f"  depth {d:2d}: {tr:.3f} / {te:.3f}")
best_depth = list(depths)[int(np.argmax(test_scores))]
print(f"Best max_depth on test set: {best_depth} "
      f"(accuracy {max(test_scores):.4f})")
gap_shallow = train_scores[2] - test_scores[2]
gap_deep = train_scores[-1] - test_scores[-1]
print(f"Train-test gap at depth 3: {gap_shallow:.3f} | at depth 15: {gap_deep:.3f}")
print("Note: train accuracy keeps rising as the tree gets deeper, but test "
      "accuracy stays roughly flat (~0.78-0.84). The widening train-test gap "
      "shows the deeper trees are memorising the training data (overfitting).")

plt.figure(figsize=(7, 5))
plt.plot(list(depths), train_scores, marker="o", label="Train accuracy")
plt.plot(list(depths), test_scores, marker="o", label="Test accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: effect of max_depth")
plt.legend()
plt.tight_layout()
plt.savefig("max_depth_tuning.png", dpi=150)
plt.close()

# Bonus (listed in week topics): Random Forest
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xt_train, yt_train)
print(f"\nRandom Forest accuracy: {accuracy_score(yt_test, rf.predict(Xt_test)):.4f}")
