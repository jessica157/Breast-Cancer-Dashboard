import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin


class ClusterClassifier(ClassifierMixin, BaseEstimator):
    """K-Means / K-Median / K-Medoids sebagai classifier.

    Cluster dibentuk TANPA label. Label hanya dipakai setelahnya untuk
    menghitung proporsi Malignant di setiap cluster.
    """

    def __init__(self, method='kmeans', n_clusters=2, n_init=10,
                 max_iter=100, random_state=42):
        self.method = method
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def _distance(self, A, B):
        metric = 'sqeuclidean' if self.method == 'kmeans' else 'cityblock'
        return cdist(A, B, metric=metric)

    def _update_center(self, points):
        if self.method == 'kmeans':
            return points.mean(axis=0)
        if self.method == 'kmedian':
            return np.median(points, axis=0)
        # kmedoids: titik data asli dengan total jarak terkecil ke anggota cluster
        return points[self._distance(points, points).sum(axis=1).argmin()]

    def _run_once(self, X, rng):
        # inisialisasi ala k-means++
        centers = X[[rng.integers(len(X))]]
        while len(centers) < self.n_clusters:
            d = self._distance(X, centers).min(axis=1)
            centers = np.vstack([centers, X[rng.choice(len(X), p=d / d.sum())]])

        for _ in range(self.max_iter):
            labels = self._distance(X, centers).argmin(axis=1)
            new_centers = np.array([
                self._update_center(X[labels == k]) if np.any(labels == k) else centers[k]
                for k in range(self.n_clusters)
            ])
            if np.allclose(new_centers, centers):
                break
            centers = new_centers

        dist = self._distance(X, centers)
        return centers, dist.argmin(axis=1), dist.min(axis=1).sum()

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        runs = [self._run_once(X, rng) for _ in range(self.n_init)]
        self.cluster_centers_, self.labels_, self.inertia_ = min(runs, key=lambda r: r[2])
        self.classes_ = np.array([0, 1])
        self.cluster_proba_ = np.array([
            y[self.labels_ == k].mean() if np.any(self.labels_ == k) else y.mean()
            for k in range(self.n_clusters)
        ])
        return self

    def predict_cluster(self, X):
        return self._distance(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def predict_proba(self, X):
        p = self.cluster_proba_[self.predict_cluster(X)]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
