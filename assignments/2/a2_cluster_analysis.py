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

# kmeans on 512 dimensional data
# k2 PCA in 2 dimensions
# kmeans on reduced dimension data

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

reduce_to_2D = PCA(n_components=2)
reduce_to_2D.fit(embeddings)
transformed_data = reduce_to_2D.transform(embeddings)

def kmeans_on_512D_embeddings(n_clusters=6):
    """Apply KMeans to the word_embeddings.feather file to cluster the data"""

    # Apply KMeans to the data
    kmeans = KMeansClustering(n_clusters)
    kmeans.fit(embeddings)
    labels = kmeans.predict(embeddings)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")
    
    # Plot the clusters with labels from KMeans
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=15)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=10, alpha=0.7)
    
    plt.title('KMeans Clustering on 512D Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/kmeans1_512D_clustering.png')

def kmeans_based_on_2D_vis(n_clusters=3):
    """Apply KMeans to the 2D PCA transformed data"""
    
    # Apply KMeans to the 2D transformed data
    kmeans = KMeansClustering(n_clusters)
    kmeans.fit(transformed_data)
    labels = kmeans.predict(transformed_data)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")
    
    # Plot the clusters with labels from KMeans
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=10)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    plt.title('KMeans Clustering on 2D PCA Transformed Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/k2_2D_clustering.png')
    plt.show()


def kmeans_on_5D_embeddings(n_clusters=6):
    """Apply KMeans to the word_embeddings.feather file to cluster the data"""

    # Use PCA to reduce to 5D
    reduce_to_5D = PCA(n_components=5)
    reduce_to_5D.fit(embeddings)
    transformed_data_5D = reduce_to_5D.transform(embeddings)

    # Apply KMeans to the data
    kmeans = KMeansClustering(n_clusters)
    kmeans.fit(transformed_data_5D)
    labels = kmeans.predict(transformed_data_5D)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")
    
    # Plot the clusters with labels from KMeans
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=10)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    
    plt.title('KMeans Clustering on 5D Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/kmeans3_5D_clustering.png')
    plt.show()

def gmm_on_512D_data(n_clusters = 1):
    """Apply GMM to the word_embeddings.feather file to cluster the data"""
    
    # Apply GMM to the data
    gmm = GMM(n_clusters=1)
    gmm.fit(embeddings)
    memberships = gmm.getMembership()

    labels = np.argmax(memberships, axis=1)
    print(labels)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")

    # Plot the clusters with labels from GMM
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=10)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    plt.title('GMM Clustering on 512D Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/gmm1_512D_clustering.png')
    plt.show()

def gmm_on_2D_data(n_clusters = 3):
    """Apply GMM to the 2D PCA transformed data"""
    
    # Apply GMM to the 2D transformed data
    gmm = GMM(n_clusters=n_clusters)
    gmm.fit(transformed_data)
    memberships = gmm.getMembership()

    labels = np.argmax(memberships, axis=1)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")

    # Plot the clusters with labels from GMM
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=10)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    plt.title('GMM Clustering on 2D PCA Transformed Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/gmm2_2D_clustering.png')
    plt.show()

def gmm_on_5D_data(n_clusters = 3):
    """Apply GMM to the word_embeddings.feather file to cluster the data"""
    
    # Use PCA to reduce to 5D
    reduce_to_5D = PCA(n_components=5)
    reduce_to_5D.fit(embeddings)
    transformed_data_5D = reduce_to_5D.transform(embeddings)

    # Apply GMM to the data
    gmm = GMM(n_clusters=n_clusters)
    gmm.fit(transformed_data_5D)
    memberships = gmm.getMembership()

    labels = np.argmax(memberships, axis=1)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")

    # Plot the clusters with labels from GMM
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=10)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    plt.title('GMM Clustering on 5D Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/gmm3_5D_clustering.png')
    plt.show()

def kmeans_on_512D_embeddings_5_clusters(n_clusters=5):
    """Apply KMeans to the word_embeddings.feather file to cluster the data"""

    # Apply KMeans to the data
    kmeans = KMeansClustering(n_clusters)
    kmeans.fit(embeddings)
    labels = kmeans.predict(embeddings)

    # Print all clusters with their words together on one line
    for k in range(n_clusters):
        cluster_words = [words[i] for i in range(len(labels)) if labels[i] == k]
        print(f"Cluster {k}: {', '.join(cluster_words)}")
    
    # Plot the clusters with labels from KMeans
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=labels, cmap='viridis', alpha=0.7, s=15)

    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=10, alpha=0.7)
    
    plt.title('KMeans Clustering on 512D Word Embeddings')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig('../2/figures/kmeans_512D_clustering.png')
    plt.show()



