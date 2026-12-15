"""
Week 1 - ML Fundamentals + Data Preprocessing
Covers: Assignments 1-3, Mini Project 1 (Titanic), and the Practice Set.

Put Kaggle's Titanic `train.csv` next to this file (or change CSV_PATH).
Run:  python week1_solution.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plot windows to pop up
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

CSV_PATH = "train.csv"          # Kaggle Titanic file
OUT_CSV = "titanic_cleaned.csv"

# ---------------------------------------------------------------
# Assignment 1: Load a dataset and summarise basic stats
# ---------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print("=== First 10 rows ===")          # also Practice Q1
print(df.head(10))
print("\n=== .info() ===")
df.info()
print("\n=== .describe() ===")
print(df.describe())
print("\n=== Missing values per column ===")
print(df.isnull().sum())

# ---------------------------------------------------------------
# Assignment 2: Handle missing data (mean / median imputation)
# ---------------------------------------------------------------
# Age: ~20% missing, skewed -> median is safer than mean
df["Age"] = SimpleImputer(strategy="median").fit_transform(df[["Age"]]).ravel()

# Embarked: only 2 missing, categorical -> most frequent value (mode)
df["Embarked"] = SimpleImputer(strategy="most_frequent").fit_transform(df[["Embarked"]]).ravel()

# Cabin: ~77% missing -> too sparse to impute, so drop it
df = df.drop(columns=["Cabin"])

# (Mean imputation, for comparison:  df["Age"].fillna(df["Age"].mean()))
print("\nMissing values after cleaning:\n", df.isnull().sum())

# ---------------------------------------------------------------
# Assignment 3: Encode categorical variables
# ---------------------------------------------------------------
# LabelEncoder: Sex -> 0/1 (female=0, male=1)
df["Sex"] = LabelEncoder().fit_transform(df["Sex"])

# OneHotEncoder: Embarked -> Embarked_C, Embarked_Q, Embarked_S
ohe = OneHotEncoder(sparse_output=False, dtype=int)
emb = ohe.fit_transform(df[["Embarked"]])
emb_df = pd.DataFrame(emb, columns=ohe.get_feature_names_out(["Embarked"]), index=df.index)
df = pd.concat([df.drop(columns=["Embarked"]), emb_df], axis=1)

# ---------------------------------------------------------------
# Mini Project 1: visualise Age distribution + save cleaned CSV
# ---------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True, color="steelblue")
plt.title("Age Distribution of Titanic Passengers (after imputation)")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("age_distribution.png", dpi=150)

# Drop columns that are identifiers / free text (not useful for modelling)
df = df.drop(columns=["PassengerId", "Name", "Ticket"])
df.to_csv(OUT_CSV, index=False)
print(f"\nCleaned dataset saved to {OUT_CSV} with shape {df.shape}")

# Train/test split on the cleaned Titanic data (week topic)
X = df.drop(columns=["Survived"])
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train/Test shapes:", X_train.shape, X_test.shape)

# ---------------------------------------------------------------
# Practice Set Q2-Q4: Linear Regression, house price from area
# ---------------------------------------------------------------
# No dataset was provided, so a small synthetic one is generated.
# Replace with:  houses = pd.read_csv("your_house_data.csv")
rng = np.random.default_rng(42)
area = rng.integers(500, 3500, size=200)                       # sq ft
price = 50 * area + 20000 + rng.normal(0, 15000, size=200)     # noisy linear
houses = pd.DataFrame({"area": area, "price": price})

Xh = houses[["area"]]
yh = houses["price"]
Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    Xh, yh, test_size=0.2, random_state=42
)

model = LinearRegression().fit(Xh_train, yh_train)
pred = model.predict(Xh_test)

# For regression "accuracy" = R^2 score (not classification accuracy)
print("\n=== Linear Regression ===")
print(f"R^2 score : {r2_score(yh_test, pred):.4f}")
print(f"RMSE      : {np.sqrt(mean_squared_error(yh_test, pred)):.2f}")
print(f"Slope     : {model.coef_[0]:.2f}   Intercept: {model.intercept_:.2f}")

# Q4: predict price from an area input
area_input = 1800
predicted = model.predict(pd.DataFrame({"area": [area_input]}))[0]
print(f"Predicted price for {area_input} sq ft: {predicted:,.0f}")
# Interactive version:
# area_input = float(input("Enter area in sq ft: "))
