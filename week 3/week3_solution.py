"""
Week 3 - Unsupervised Learning + Model Evaluation
Covers: Assignment 1 (K-Means on Iris), Assignment 2 (PCA), Mini Project 3
(Iris Flower Clustering) and the Practice Set (cluster centers, plots,
2D PCA, explained variance). Also the elbow method and model saving/loading.

The Iris dataset comes built into scikit-learn, so no download is needed.
Run:  python week3_solution.py
"""
import pickle
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plot windows to pop up
import matplotlib.pyplot as plt
from scipy.stats import mode
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, accuracy_score,
                             silhouette_score)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# ---------------------------------------------------------------
# Load the Iris dataset
# ---------------------------------------------------------------
iris = load_iris()
feature_names = iris.feature_names
X = pd.DataFrame(iris.data, columns=feature_names)
y_true = iris.target                      # 0=setosa, 1=versicolor, 2=virginica
class_names = iris.target_names

df = X.copy()
df["species"] = [class_names[i] for i in y_true]
df.to_csv("iris.csv", index=False)        # saved so the repo has the dataset
print("Dataset shape:", X.shape)
print(df.head(), "\n")

# Scaling (week focus): K-Means and PCA use distances/variance, so features
# should be on the same scale.
X_scaled = StandardScaler().fit_transform(X)

# ===============================================================
# Assignment 1 + Mini Project 3 + Practice Q1: K-Means (k = 3)
# ===============================================================
print("=" * 60)
print("K-MEANS CLUSTERING (k = 3)")
print("=" * 60)
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Practice Q1: cluster centers (shown in original units, not scaled units)
centers_orig = pd.DataFrame(
    StandardScaler().fit(X).inverse_transform(kmeans.cluster_centers_),
    columns=feature_names,
)
centers_orig.index.name = "cluster"
print("Cluster centers (original units, cm):\n", centers_orig.round(2), "\n")

# ---------------------------------------------------------------
# Mini Project 3: compare predicted clusters vs true labels
# ---------------------------------------------------------------
print("Predicted clusters vs true species (rows = species):")
print(pd.crosstab(pd.Series([class_names[i] for i in y_true], name="true species"),
                  pd.Series(clusters, name="cluster")), "\n")

# Cluster numbers are arbitrary (cluster 0 is not necessarily species 0), so
# map each cluster to the most common true species inside it.
mapped = np.zeros_like(clusters)
for c in range(3):
    mapped[clusters == c] = mode(y_true[clusters == c], keepdims=False).mode
print(f"Accuracy after mapping clusters to species: {accuracy_score(y_true, mapped):.4f}")
print(f"Adjusted Rand Index (1.0 = perfect match) : {adjusted_rand_score(y_true, clusters):.4f}")
print(f"Silhouette score                          : {silhouette_score(X_scaled, clusters):.4f}\n")

# ===============================================================
# Elbow method for choosing K
# ===============================================================
inertias = []
k_range = range(1, 11)
for k in k_range:
    inertias.append(KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled).inertia_)

plt.figure(figsize=(7, 5))
plt.plot(list(k_range), inertias, marker="o")
plt.axvline(3, color="r", linestyle="--", label="k = 3")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow Method for Iris")
plt.legend()
plt.tight_layout()
plt.savefig("elbow_method.png", dpi=150)
plt.close()

# ===============================================================
# Assignment 2 + Practice Q3, Q4: PCA to 2D, explained variance
# ===============================================================
print("=" * 60)
print("PCA (4 features -> 2 components)")
print("=" * 60)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Explained variance ratio:", pca.explained_variance_ratio_.round(4))
print(f"Total variance kept by 2 components: {pca.explained_variance_ratio_.sum():.4f}")
print("Reduced shape:", X_pca.shape, "\n")

full_pca = PCA().fit(X_scaled)
print("All 4 components' variance ratio:", full_pca.explained_variance_ratio_.round(4))

# ===============================================================
# Practice Q2 + Mini Project 3: visualise clusters (scatter plots)
# ===============================================================
colors = ["tab:blue", "tab:orange", "tab:green"]

# (a) K-Means clusters on two original features (petal length vs petal width)
plt.figure(figsize=(7, 5))
for c in range(3):
    m = clusters == c
    plt.scatter(X.iloc[m, 2], X.iloc[m, 3], c=colors[c], label=f"Cluster {c}", edgecolor="k", linewidth=0.3)
plt.scatter(centers_orig.iloc[:, 2], centers_orig.iloc[:, 3], c="red", marker="X", s=200,
            edgecolor="k", label="Centers")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.title("K-Means Clusters (k=3) on Iris")
plt.legend()
plt.tight_layout()
plt.savefig("kmeans_clusters.png", dpi=150)
plt.close()

# (b) Side by side in PCA space: predicted clusters vs true species
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
for c in range(3):
    axes[0].scatter(X_pca[clusters == c, 0], X_pca[clusters == c, 1], c=colors[c],
                    label=f"Cluster {c}", edgecolor="k", linewidth=0.3)
    axes[1].scatter(X_pca[y_true == c, 0], X_pca[y_true == c, 1], c=colors[c],
                    label=class_names[c], edgecolor="k", linewidth=0.3)
axes[0].set_title("K-Means predicted clusters")
axes[1].set_title("True species labels")
for ax in axes:
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
plt.suptitle("Iris in 2D (PCA): clusters vs true labels")
plt.tight_layout()
plt.savefig("pca_clusters_vs_true.png", dpi=150)
plt.close()

# ===============================================================
# Model saving / loading (joblib and pickle)
# ===============================================================
joblib.dump(kmeans, "kmeans_model.joblib")
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

loaded = joblib.load("kmeans_model.joblib")
with open("kmeans_model.pkl", "rb") as f:
    loaded_pkl = pickle.load(f)

# Predict a new flower with the loaded model (scale it the same way first)
scaler = StandardScaler().fit(X)
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=feature_names)
print("\nLoaded model (joblib) predicts cluster:", loaded.predict(scaler.transform(new_flower))[0])
print("Loaded model (pickle) predicts cluster:", loaded_pkl.predict(scaler.transform(new_flower))[0])
print("Saved: kmeans_model.joblib, kmeans_model.pkl")
