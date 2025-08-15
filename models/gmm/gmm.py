import numpy as np
from scipy.stats import multivariate_normal
import copy

class GMM:
    def __init__(self,max_iters = 100, n_clusters = 3):
        self.max_iters = max_iters
        self.n_clusters = n_clusters
        self.means = None
        self.covariances = None
        self.priors = None
        self.responsibilities = None

    def _initialize_parameters(self):
        # Initialize means by randomly selecting samples from the data
        random_sample_idxs = np.random.choice(self.n_samples, self.n_clusters, replace=False)
        self.means = self.X[random_sample_idxs]

        # Initialize covariances as identity matrices
        self.covariances = np.array([np.eye(self.n_features) for _ in range(self.n_clusters)])

        # Initialize priors using random values and divide by their sum to ensure they sum to 1
        self.priors = np.random.random(self.n_clusters)
        self.priors /= np.sum(self.priors)

    def _e_step(self):
        self.responsibilities = np.zeros((self.n_samples, self.n_clusters))

        for j in range(self.n_clusters):
            self.responsibilities[:, j] = self.priors[j] * multivariate_normal.pdf(self.X, mean = self.means[j], cov = self.covariances[j], allow_singular=True)

        total_responsibilities = np.sum(self.responsibilities, axis=1,keepdims=True)
        # Replace 0 with 1 to avoid division by zero
        total_responsibilities = np.where(total_responsibilities == 0, 1, total_responsibilities)
        self.responsibilities = self.responsibilities / total_responsibilities
    
    def _m_step(self):
        for k in range(self.n_clusters):
            Nk = np.sum(self.responsibilities[:, k])
            self.means[k] = np.sum(self.responsibilities[:, k].reshape(-1, 1) * self.X, axis=0) / Nk
            self.covariances[k] = np.dot((self.responsibilities[:, k].reshape(-1, 1) * (self.X - self.means[k])).T, (self.X - self.means[k])) / Nk
            self.priors[k] = Nk / self.n_samples
    
    def getLogLikelihood(self):
        likelihoods = np.zeros((self.n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            likelihoods[:, k] = self.priors[k] * multivariate_normal.pdf(self.X, mean=self.means[k], cov=self.covariances[k], allow_singular=True)

        total_likelihood = np.sum(likelihoods, axis=1)
        log_likelihood = np.sum(np.log(total_likelihood))
        return log_likelihood
    
    def getLikelihood(self):
        likelihood = np.zeros((self.n_samples, self.n_clusters))

        for k in range(self.n_clusters):
            likelihood[:, k] = self.priors[k] * multivariate_normal.pdf(self.X, mean=self.means[k], cov=self.covariances[k], allow_singular=True)

        total_likelihood = np.sum(likelihood, axis=1)
        overall_likelihood = np.prod(total_likelihood + 1e-10)

        return overall_likelihood
    
    def fit(self, X):
        self.X = X
        self.n_samples, self.n_features = X.shape
        self._initialize_parameters()
        
        for iteration in range(self.max_iters):
            # Use copy.deepcopy to store the previous parameters since np.copy only stores pointers
            prev_log_likelihood = self.getLogLikelihood()
            prev_means = copy.deepcopy(self.means)
            prev_covariances = copy.deepcopy(self.covariances)
            prev_priors = copy.deepcopy(self.priors)
            prev_responsibilities = copy.deepcopy(self.responsibilities)
            
            self._e_step()
            self._m_step()
            
            log_likelihood = self.getLogLikelihood()
            
            if np.abs(log_likelihood - prev_log_likelihood) < 1e-6:
                # Convergence condition
                break

            if log_likelihood < prev_log_likelihood:
                # Case where initializations are bad
                self.means = prev_means
                self.covariances = prev_covariances
                self.priors = prev_priors
                self.responsibilities = prev_responsibilities
                break

    def getParams(self):
        """Return the parameters of the Gaussian components."""
        return {
            'means': self.means,
            'covariances': self.covariances,
            'priors': self.priors
        }
    
    def getMembership(self):
        return self.responsibilities

    def aic(self):
        """Akaike information criterion for the current model on the input X."""
        m = self.n_clusters * self.n_features
        c = self.n_clusters * self.n_features *(self.n_features + 1) / 2
        p = self.n_clusters - 1
        parameters = m + p + c
        return 2*parameters - 2*self.getLogLikelihood()
        
    def bic(self):
        """Bayesian information criterion for the current model on the input X."""
        m = self.n_clusters * self.n_features
        c = self.n_clusters * self.n_features *(self.n_features + 1) / 2
        p = self.n_clusters - 1
        parameters = m + p + c
        return np.log(self.n_samples) * parameters - 2 * self.getLogLikelihood()