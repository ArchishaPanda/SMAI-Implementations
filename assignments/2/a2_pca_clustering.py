import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.k_means.k_means import KMeansClustering
from models.pca.pca import PCA
from models.gmm.gmm import GMM
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Import GaussianMixture
from sklearn.mixture import GaussianMixture

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

def kmeans_from_2D_vis(n_clusters=3):
    """Apply KMeans to the word_embeddings.feather file to cluster the data"""
    # Apply KMeans to the transformed data
    kmeans = KMeansClustering(n_clusters)
    kmeans.fit(embeddings)
    labels = kmeans.predict(embeddings)

    # Print the WCSS
    print("The WCSS of the data is: ", kmeans.getCost(embeddings))

def scree_plot():
    """Generate a scree plot to visualize explained variance by components"""
    # Apply PCA to the data
    pca = PCA(n_components=2)
    pca.fit(embeddings)
    
    if pca.explained_variance is None:
        raise Exception("PCA is not fitted yet. Call the fit() method first.")
    
    # Compute explained variance ratio
    explained_variance_ratio = pca.explained_variance / np.sum(pca.explained_variance)

    # Plot the explained variance
    plt.figure(figsize=(8, 6))
    # plt.plot(np.arange(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o', color='b', markersize=1)
    plt.plot(np.arange(1, 41), explained_variance_ratio[:40], color='b')

    plt.xlabel('Principal Components')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Scree Plot')
    plt.grid(True)
    plt.savefig('../2/figures/scree_plot.png')

def reduce_embeddings_to_5D():
    """Reduce the embeddings to 5 dimensions using PCA"""
    # Apply PCA to the data
    pca = PCA(n_components=5)
    pca.fit(embeddings)
    transformed_data = pca.transform(embeddings)
    return transformed_data

reduced_datset = reduce_embeddings_to_5D()

def optimal_clusters_kmeans_for_reduced_data():
    """Find the optimal number of clusters for the reduced dataset"""
    # Find the optimal number of clusters using the elbow method
    WCSS = []
    for i in range(1, 11):
        kmeans = KMeansClustering(i)
        kmeans.fit(reduced_datset)
        WCSS.append(kmeans.getCost(reduced_datset))
    
    # Plot the elbow method
    plt.figure(figsize=(8, 6))
    plt.plot(np.arange(1, 11), WCSS, marker='o', color='b')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.title('Elbow Method for Optimal Number of Clusters')
    plt.grid(True)
    plt.savefig('../2/figures/optimal_clusters_kmeans_for_reduced_data.png')

def perform_kmeans_on_reduced_data():
    """Perform KMeans on the reduced dataset with 6 clusters"""
    kmeans = KMeansClustering(6)
    kmeans.fit(reduced_datset)
    labels = kmeans.predict(reduced_datset)

    # Print the WCSS
    print("The WCSS of the reduced data is: ", kmeans.getCost(reduced_datset))
    return labels

def gmm_on_embeddings_data_3_clusters():
    """Apply GMM to the word_embeddings.feather file to cluster the data"""
    # Apply GMM to the transformed data
    gmm = GMM(n_clusters=3)
    gmm.fit(embeddings)
    responsibilities = gmm.getMembership()

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)  
    likelihood = gmm.getLogLikelihood() / embeddings.shape[0]
    print("The log likelihood of the data is: ", likelihood)

def gmm_on_2D_embeddings_data_sklearn():
    """Apply GMM to the word_embeddings.feather file to cluster the data using sklearn"""
    from sklearn.mixture import GaussianMixture

    # Apply PCA to the data
    pca = PCA(n_components=2)
    pca.fit(embeddings)
    transformed_data = pca.transform(embeddings)

    transformed_data = np.real(transformed_data)

    # Apply GMM to the transformed data
    gmm = GaussianMixture(n_components=3)
    gmm.fit(transformed_data)
    responsibilities = gmm.predict_proba(transformed_data)

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)  
    print("The log likelihood of the data sklearn is: ", gmm.score(transformed_data))


    # Plot the results
    plt.figure(figsize=(20, 10))

    plt.subplot(1,2,1)
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], s=15)
    plt.title('PCA Transformation')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')

    plt.subplot(1,2,2)
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, s=15)
    plt.title('GMM Clustering on PCA-transformed Data')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.savefig('../2/figures/gmm_on_2D_embeddings_data_sklearn.png')

    # Optionally, annotate the plot with words
    # for i, word in enumerate(words):
    #     plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    # plt.title('GMM Clustering on PCA-transformed Data with Words')
    # plt.savefig('../2/figures/gmm_on_2D_embeddings_data_sklearn_with_words.png')

def optimal_clusters_gmm_for_reduced_data():
    """Find the optimal number of clusters for the reduced dataset using GMM"""
    # Find the optimal number of clusters using the aic and bic method
    aic_values = []
    bic_values = []
    cluster_range = range(1, 11)

    for k in cluster_range:
        gmm = GMM(n_clusters=k)
        gmm.fit(reduced_datset)

        aic_values.append(gmm.aic())
        bic_values.append(gmm.bic())

    # Plot the aic and bic values
    plt.figure(figsize=(8, 6))
    plt.plot(cluster_range, aic_values, marker='o', label='AIC', color='red')
    plt.plot(cluster_range, bic_values, marker='o', label='BIC', color='blue')
    plt.title('AIC and BIC for Different Numbers of Clusters')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Criterion Value')
    plt.legend()
    plt.savefig('../2/figures/optimal_clusters_gmm_for_reduced_data.png')
    plt.show()

def apply_gmm_to_reduced_using_optimal():
    """Apply GMM to the reduced dataset using the optimal number of clusters"""
    gmm = GMM(n_clusters=3)
    gmm.fit(reduced_datset)
    responsibilities = gmm.getMembership()
    labels = np.argmax(responsibilities, axis=1)
    print("The log likelihood on the reduced data is: ", gmm.getLogLikelihood() / reduced_datset.shape[0])
    return labels