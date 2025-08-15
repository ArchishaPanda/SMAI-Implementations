import numpy as np

class PcaAutoencoder():
    def __init__(self, n_components):
        self.n_components = n_components
        self.eigenvectors = None
        self.eigenvalues = None
        self.mean = None

    def fit(self, X):
        # Standardize the data
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Calculate covariance matrix
        covariance_matrix = np.cov(X_centered, rowvar=False)

        # Compute eigenvalues and eigenvectors
        self.eigenvalues, self.eigenvectors = np.linalg.eigh(covariance_matrix)

        # Sort the eigenvalues and corresponding eigenvectors
        sorted_indices = np.argsort(self.eigenvalues)[::-1]
        self.eigenvalues = self.eigenvalues[sorted_indices]
        self.eigenvectors = self.eigenvectors[:, sorted_indices]

        # Keep only the top n_components eigenvectors
        self.eigenvectors = self.eigenvectors[:, :self.n_components]

    def encode(self, X):
        X_centered = X - self.mean
        Z = np.dot(X_centered, self.eigenvectors)
        return Z

    def forward(self, Z):
        X_reconstructed = np.dot(Z, self.eigenvectors.T) + self.mean
        return X_reconstructed