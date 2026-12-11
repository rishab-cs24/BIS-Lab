
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Evolutionary Clustering Algorithm
def evolutionary_clustering(X, k, seed=42, population_size=40, generations=60):
    rng = np.random.default_rng(seed)
    n = len(X)

    base = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)

    def fitness(labels):
        if len(np.unique(labels)) < k:
            return -1
        return silhouette_score(X, labels)

    population = []
    for _ in range(population_size):
        child = base.copy()
        mask = rng.random(n) < 0.08
        child[mask] = rng.integers(0, k, mask.sum())
        population.append(child)

    best = base.copy()
    best_score = fitness(base)

    for _ in range(generations):
        scores = np.array([fitness(ch) for ch in population])
        idx = np.argmax(scores)

        if scores[idx] > best_score:
            best = population[idx].copy()
            best_score = scores[idx]

        new_population = [best.copy()]

        while len(new_population) < population_size:
            a, b = rng.choice(population_size, 2, replace=False)
            p1, p2 = population[a], population[b]

            mask = rng.random(n) < 0.5
            child = np.where(mask, p1, p2).copy()

            mutation = rng.random(n) < 0.03
            child[mutation] = rng.integers(0, k, mutation.sum())

            new_population.append(child)

        population = new_population

    return best, best_score


# Three different test cases
cases = [
    ("Case 1", 180, 2, 3, 10),
    ("Case 2", 240, 4, 4, 15),
    ("Case 3", 300, 5, 5, 18)
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for i, (name, samples, features, k, spread) in enumerate(cases):

    X, _ = make_blobs(
        n_samples=samples,
        centers=k,
        n_features=features,
        cluster_std=spread,
        random_state=10+i
    )

    labels, score = evolutionary_clustering(
        X, k, seed=100+i
    )

    print("\n", name)
    print("Number of Data Points:", samples)
    print("Number of Features:", features)
    print("Number of Clusters:", k)
    print("Silhouette Score:", round(score, 4))
    print("Cluster Sizes:", np.bincount(labels, minlength=k))

    # Reduce dimensions for visualization
    X_2d = PCA(n_components=2).fit_transform(X)

    axes[i].scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="viridis",
        s=25
    )

    axes[i].set_title(name + " - Evolutionary Clustering")
    axes[i].set_xlabel("Principal Component 1")
    axes[i].set_ylabel("Principal Component 2")
    axes[i].grid(alpha=0.3)

plt.tight_layout()
plt.show()
