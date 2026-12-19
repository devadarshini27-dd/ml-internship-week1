# Week 4 Capstone: Heart Disease Prediction

A complete machine learning pipeline that predicts whether a patient is likely to have heart disease from 13 clinical measurements.

> Learning project only. This is not a medical tool.

## Dataset
Kaggle "Heart Disease UCI" (`heart.csv`): 303 patients, 13 features, and a `target` column (1 = heart disease, 0 = no heart disease). There are no missing values and 1 duplicate row, which was removed (302 rows used). The classes are fairly balanced (165 disease, 138 healthy).

| Feature group | Columns |
|---|---|
| Numeric (scaled) | age, trestbps (resting BP), chol, thalach (max heart rate), oldpeak |
| Categorical (one-hot encoded) | sex, cp (chest pain type), fbs, restecg, exang, slope, ca, thal |

## Workflow
1. **Cleaning:** checked for missing values and removed the duplicate row.
2. **Preprocessing:** `StandardScaler` for numeric columns and `OneHotEncoder` for categorical ones, built inside a scikit-learn `Pipeline` so the test data never leaks into scaling.
3. **Split:** 80% train / 20% test, stratified by target.
4. **Models:** Logistic Regression and Decision Tree (max_depth = 4).
5. **Evaluation:** accuracy, precision, recall, F1, confusion matrix and ROC curve.
6. **Validation:** 5-fold cross-validation with `cross_val_score`.
7. **Tuning:** `GridSearchCV` over C, kernel and gamma for an SVM.
8. **Saving:** the final pipeline is saved with `joblib`, then loaded to predict on new patients.

## Results (held-out test set, 61 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.853** | 0.853 | 0.879 | 0.866 | **0.897** |
| Decision Tree | 0.787 | 0.778 | 0.848 | 0.812 | 0.844 |
| SVM (tuned) | 0.820 | 0.789 | 0.909 | n/a | 0.896 |

- **5-fold cross-validation accuracy:** Logistic Regression 0.864, Decision Tree 0.778.
- **Best SVM parameters:** C = 10, gamma = 0.01, kernel = rbf (CV accuracy 0.863).
- **Confusion matrix (Logistic Regression):** 23 true negatives, 5 false positives, 4 false negatives, 29 true positives.

Logistic Regression is the best model here. It beats the Decision Tree on every metric and matches the tuned SVM on ROC AUC while being simpler and easier to explain.

**Why recall matters:** in a screening task, a missed patient (false negative) is worse than a false alarm, so recall is the metric to watch. Logistic Regression missed 4 of 33 patients with the disease.

## Files
| File | What it is |
|---|---|
| `heart_disease_capstone.py` | The full pipeline code |
| `heart.csv` | The dataset |
| `eda_overview.png` | Class balance and correlation heatmap |
| `confusion_matrices.png` | Confusion matrices for both models |
| `roc_curve.png` | ROC curves with AUC |
| `feature_importance.png` | Top features from Logistic Regression |
| `model_results.csv` | Metrics table |
| `heart_model.joblib` | Saved model (preprocessing + classifier) |

## How to run
```
pip install pandas scikit-learn matplotlib seaborn joblib
python heart_disease_capstone.py
```

## Limitations
- Only about 300 patients, so results vary with the train/test split (cross-validation scores range from 0.77 to 0.93 across folds).
- The model was not clinically validated and should not be used for real diagnosis.
