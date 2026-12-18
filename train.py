"""
Wine Clustering: K-Means vs Gaussian Mixture (Unsupervised Learning)
--------------------------------------------------------------------
178 wines, each described by 13 chemical measurements (alcohol,
acidity, colour, etc.). The models are NOT told which grape variety
each wine is. They must find the natural groups on their own.

Afterwards we compare the groups they found with the real grape
varieties, to see how well unsupervised learning recovered them.

Methods:
  1. K-Means clustering
  2. Gaussian Mixture Model (fitted with the EM algorithm)
  3. PCA to squash 13 measurements into 2 for plotting

Run:  python train.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

os.makedirs("results", exist_ok=True)

# 1. Load data. y (the real variety) is kept aside and only used at the end.
data = load_wine()
X, y = data.data, data.target
print(f"Dataset: {X.shape[0]} wines, {X.shape[1]} measurements each")

# 2. Scale: measurements have very different ranges (e.g. proline ~1000, hue ~1)
X_scaled = StandardScaler().fit_transform(X)

# 3. How many groups? Try k = 2..8 and check two scores:
#    inertia (elbow method: lower is tighter) and silhouette (higher is better)
ks = range(2, 9)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))
best_k = list(ks)[int(np.argmax(silhouettes))]
print(f"Best number of groups by silhouette score: k = {best_k}")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(list(ks), inertias, "o-", color="#4C72B0")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia (elbow)", color="#4C72B0")
ax2 = ax1.twinx()
ax2.plot(list(ks), silhouettes, "s--", color="#C44E52")
ax2.set_ylabel("Silhouette score", color="#C44E52")
plt.title("Choosing the number of groups")
plt.tight_layout()
plt.savefig("results/choosing_k.png", dpi=120)
plt.close()

# 4. Fit both methods with the chosen k
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_scaled)
gmm = GaussianMixture(n_components=best_k, n_init=5, random_state=42).fit(X_scaled)
labels = {"K-Means": kmeans.labels_, "Gaussian Mixture (EM)": gmm.predict(X_scaled)}

# 5. Compare with the real varieties.
#    Adjusted Rand Index: 1.0 = groups match the real varieties perfectly, 0 = random
print()
for name, lab in labels.items():
    ari = adjusted_rand_score(y, lab)
    sil = silhouette_score(X_scaled, lab)
    print(f"{name:24s} match with real varieties (ARI): {ari:.3f}   silhouette: {sil:.3f}")

# 6. Plot: PCA to 2D, coloured by real variety vs by each method's groups
pca = PCA(n_components=2).fit(X_scaled)
X2 = pca.transform(X_scaled)
print(f"\nPCA: 2 components keep {pca.explained_variance_ratio_.sum():.0%} of the information")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharex=True, sharey=True)
panels = [("Real grape varieties (hidden from models)", y)] + list(labels.items())
for ax, (title, lab) in zip(axes, panels):
    ax.scatter(X2[:, 0], X2[:, 1], c=lab, cmap="viridis", s=25, alpha=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("PCA 1")
axes[0].set_ylabel("PCA 2")
plt.suptitle("Wines plotted in 2D with PCA")
plt.tight_layout()
plt.savefig("results/clusters_pca.png", dpi=120)
plt.close()

print("Charts saved in the 'results' folder.")
