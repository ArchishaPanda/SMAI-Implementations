import numpy as np

class PCA:
    def __init__(self,n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.explained_variance = None

    def fit(self,X):
        """Compute the principal components of dataset"""
        # Center the data by subtracting the mean
        self.mean = np.mean(X,axis=0)
        X_normalised = X - self.mean

        # Compute the covariance matrix
        covariance_matrix = np.cov(X_normalised, rowvar=False)

        # Perform eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Sort the eigenvectors and eigenvalues by decreasing eigenvalues
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:,sorted_indices]
        eigenvalues = eigenvalues[sorted_indices]

        # Select top n components
        self.components = eigenvectors[:,:self.n_components]

        # Compute the explained variance
        self.explained_variance = eigenvalues

    
    def transform(self,X):
        """Project data onto the principal components"""
        if self.components is None:
            raise Exception("PCA is not fitted yet. Call the fit() method first.")
        
        X_normalised = X - self.mean

        # Project the data onto the principal components
        return np.dot(X_normalised,self.components)

    def inverse_transform(self, X_transformed):
        """Reconstruct original data from transformed data"""
        # Reconstruct the data by reversing the transformation
        return np.dot(X_transformed, self.components.T) + self.mean

    def checkPCA(self, X):
        """Check if PCA reduces dimensions correctly by reconstructing the data"""
        if self.components is None:
            raise Exception("PCA is not fitted yet. Call the fit() method first.")
        
        # Perform transformation
        X_transformed = self.transform(X)

        # Reconstruct the data using inverse transformation
        X_reconstructed = self.inverse_transform(X_transformed)

        # Check if the reconstructed data is close to the original data
        return np.allclose(X, X_reconstructed, atol=1.1)

    def reconstruction_error(self, X):
        """Compute the mean squared reconstruction error between original and reconstructed data"""
        # Transform and inverse transform the data
        X_transformed = self.transform(X)
        X_reconstructed = self.inverse_transform(X_transformed)

        # Compute the reconstruction error (mean squared error)
        mse = np.mean((X - X_reconstructed) ** 2)
        return mse