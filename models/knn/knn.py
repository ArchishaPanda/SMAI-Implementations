import numpy as np
from collections import Counter

class InitialKNN:
    def __init__(self, k=3, distance_metric='euclidean'):
        self.k = k
        self.distance_metric = distance_metric

    def set_k(self, k):
        self.k = k

    def get_k(self):
        return self.k

    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def get_distance_metric(self):
        return self.distance_metric

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def _manhattan_distance(self, x1, x2):
        return np.sum(np.abs(x1 - x2))
    
    def _cosine_distance(self, x1, x2):
        dot_product = np.dot(x1, x2)        
        norm_x1 = np.linalg.norm(x1)
        norm_x2 = np.linalg.norm(x2)        
        cosine_similarity = dot_product / (norm_x1 * norm_x2)        
        cosine_distance = 1 - cosine_similarity        
        return cosine_distance

    def _compute_distance(self, x1, x2):
        if self.distance_metric == 'euclidean':
            return self._euclidean_distance(x1, x2)
        elif self.distance_metric == 'manhattan':
            return self._manhattan_distance(x1, x2)
        elif self.distance_metric == 'cosine' :
            return self._cosine_distance(x1,x2)
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        predictions = [self._predict_single(x) for x in X_test]
        return np.array(predictions)

    def _predict_single(self, x):
        distances = [self._compute_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

class MostOptimizedKNN:
    def __init__(self, k=3, distance_metric='euclidean', batch_size=50):
        self.k = k
        self.distance_metric = distance_metric
        self.batch_size = batch_size

    def set_k(self, k):
        self.k = k

    def get_k(self):
        return self.k

    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def get_distance_metric(self):
        return self.distance_metric

    def _euclidean_distance(self, X1, X2):
        return np.sqrt(np.sum((X1[:, np.newaxis] - X2) ** 2, axis=2))

    def _manhattan_distance(self, X1, X2):
        return np.sum(np.abs(X1[:, np.newaxis] - X2), axis=2)

    def _cosine_distance(self, X1, X2):
        dot_product = np.dot(X1, X2.T)
        norm_X1 = np.linalg.norm(X1, axis=1, keepdims=True)
        norm_X2 = np.linalg.norm(X2, axis=1)
        cosine_similarity = dot_product / (norm_X1 * norm_X2)
        cosine_distance = 1 - cosine_similarity
        return cosine_distance

    def _compute_distance(self, X_batch):
        if self.distance_metric == 'euclidean':
            distances = self._euclidean_distance(X_batch, self.X_train)
        elif self.distance_metric == 'manhattan':
            distances = self._manhattan_distance(X_batch, self.X_train)
        elif self.distance_metric == 'cosine':
            distances = self._cosine_distance(X_batch, self.X_train)
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
        return distances

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        predictions = []
        i = 0
        while i < X_test.shape[0]:
            X_batch = X_test[i:i+self.batch_size]
            batch_distances = self._compute_distance(X_batch)

            for distance in batch_distances:
                k_indices = np.argsort(distance)[:self.k]
                k_nearest_labels = self.y_train[k_indices]
                most_common = Counter(k_nearest_labels).most_common(1)
                predictions.append(most_common[0][0])

            i += self.batch_size        
        return predictions
    
class BestKNN:
    def __init__(self):
        self.k = 25
        self.distance_metric = 'manhattan'
        self.batch_size = 50

    def set_k(self, k):
        self.k = k

    def get_k(self):
        return self.k

    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def get_distance_metric(self):
        return self.distance_metric

    def _euclidean_distance(self, X1, X2):
        return np.sqrt(np.sum((X1[:, np.newaxis] - X2) ** 2, axis=2))

    def _manhattan_distance(self, X1, X2):
        return np.sum(np.abs(X1[:, np.newaxis] - X2), axis=2)

    def _cosine_distance(self, X1, X2):
        dot_product = np.dot(X1, X2.T)
        norm_X1 = np.linalg.norm(X1, axis=1, keepdims=True)
        norm_X2 = np.linalg.norm(X2, axis=1)
        cosine_similarity = dot_product / (norm_X1 * norm_X2)
        cosine_distance = 1 - cosine_similarity
        return cosine_distance

    def _compute_distance(self, X_batch):
        if self.distance_metric == 'euclidean':
            distances = self._euclidean_distance(X_batch, self.X_train)
        elif self.distance_metric == 'manhattan':
            distances = self._manhattan_distance(X_batch, self.X_train)
        elif self.distance_metric == 'cosine':
            distances = self._cosine_distance(X_batch, self.X_train)
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
        return distances

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        predictions = []
        i = 0
        while i < X_test.shape[0]:
            X_batch = X_test[i:i+self.batch_size]
            batch_distances = self._compute_distance(X_batch)

            for distance in batch_distances:
                k_indices = np.argsort(distance)[:self.k]
                k_nearest_labels = self.y_train[k_indices]
                most_common = Counter(k_nearest_labels).most_common(1)
                predictions.append(most_common[0][0])

            i += self.batch_size        
        return predictions

    