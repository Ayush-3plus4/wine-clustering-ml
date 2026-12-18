# Wine Clustering: K-Means vs Gaussian Mixture (Unsupervised Learning)

A machine learning project in Python that finds natural groups in data **without being told the answers**. This is unsupervised learning.

Built to practise ideas from **MITx 6.86x: Machine Learning with Python**: clustering, K-Means, Gaussian mixture models and the EM algorithm.

## Data

The scikit-learn wine dataset: **178 wines**, each described by **13 chemical measurements** (alcohol, acidity, colour intensity, proline and more). The real grape variety of each wine is known, but it is **hidden from the models** and only used at the end to check their work.

## Method

1. **Scale** every measurement to the same range (StandardScaler).
2. **Choose the number of groups** by trying k = 2 to 8 and comparing inertia (elbow method) and silhouette score.
3. Fit **K-Means** and a **Gaussian Mixture Model** (trained with the EM algorithm).
4. Compare the groups found with the real varieties using the **Adjusted Rand Index** (1.0 = perfect match, 0 = random).
5. Use **PCA** to compress 13 measurements into 2 so the groups can be plotted.

## Results

- The silhouette score picked **k = 3**, which matches the **3 real grape varieties**, even though the models never saw them.

| Method | Match with real varieties (ARI) | Silhouette score |
|---|---|---|
| **K-Means** | **0.897** | 0.285 |
| Gaussian Mixture (EM) | 0.880 | 0.284 |

- PCA with 2 components keeps about **55%** of the information, enough to see the 3 groups clearly.

**What I learned:** unsupervised learning can recover real structure from data alone. Both methods agree closely; K-Means is slightly better here because the groups are fairly round and evenly sized, which is K-Means' ideal case.

*Note on the chart:* cluster numbers are arbitrary, so the same group can get a different colour in each panel. What matters is that the same wines are grouped together.

![Choosing k](results/choosing_k.png)
![Clusters in 2D](results/clusters_pca.png)

## How to run it

```bash
pip install -r requirements.txt
python train.py
```

## Skills used

Python · scikit-learn · unsupervised learning · K-Means · Gaussian mixture models (EM) · PCA · silhouette score · elbow method · Adjusted Rand Index · matplotlib
