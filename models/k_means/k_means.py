import numpy as np

class KMeansClustering:
    def __init__(self, k, max_iter=100, tol=1e-4):
        """Initializes the KMeansClustering object"""
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = None
        self.labels = None

    def fit(self, X):
        """Fits the data to the model"""
        # X- data points
        # Select k random points as centroids
        np.random.seed(42)
        self.centroids = X[np.random.choice(X.shape[0], self.k, replace=False)]

        for i in range(self.max_iter):
            # Assign each data point to the nearest centroid
            distances = self._compute_distances(X)
            self.labels = np.argmin(distances, axis=1)

            # Compute new centroids
            new_centroids = np.array([X[self.labels == j].mean(axis=0) for j in range(self.k)])

            # Check for convergence (if centroids don't change significantly)
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                break

            self.centroids = new_centroids

    def predict(self, X):
        distances = self._compute_distances(X)
        return np.argmin(distances, axis=1)
    
    def getCost(self, X):
        """Returns the sum of the minimum distances of each data point to the centroids"""
        if self.labels is None or self.centroids is None:
            raise Exception("Model not yet fitted. Call fit() before getCost().")
        wcss = 0
        for i in range(self.k):
            wcss += np.sum(np.linalg.norm(X[self.labels == i] - self.centroids[i], axis=1) ** 2)
        return wcss
    
    def _compute_distances(self, X):
        # Calculate the distance between each point and the centroids
        return np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
