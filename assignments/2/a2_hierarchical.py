"""Apply hierarchical clustering to embeddings dataset"""
import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as hc
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import pandas as pd

from models.pca.pca import PCA

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

reduce_to_2D = PCA(n_components=2)
reduce_to_2D.fit(embeddings)
transformed_data = reduce_to_2D.transform(embeddings)

def hierarchical_clustering(method,metric):
    """Apply hierarchical clustering to the word_embeddings.feather file"""
    # Apply hierarchical clustering to the data
    Z = hc.linkage(embeddings, method = method, metric = metric)
    
    # Plot the dendrogram
    plt.figure(figsize=(20, 10))
    plt.title(f'Hierarchical Clustering Dendrogram - {method} - {metric}')
    plt.xlabel('Words')
    plt.ylabel('Distance')
    hc.dendrogram(Z, labels=words, leaf_rotation=90, leaf_font_size=5)
    plt.savefig(f'../2/figures/hierarchical_clustering/hierarchical_clustering_{method}_{metric}.png')
    plt.show()

def metric_method_analysis():
    """Apply hierarchical clustering to the word_embeddings.feather file using different methods and metrics"""
    methods = ['single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward']
    metrics = ['euclidean', 'cityblock', 'cosine']
    
    for i, method in enumerate(methods):
        for j, metric in enumerate(metrics):
            if method in ['centroid', 'median', 'ward'] and metric != 'euclidean':
                continue
            hierarchical_clustering(method, metric)
          
def cluster_analysis(method, metric):
    """Apply hierarchical clustering to the word_embeddings.feather file and return the clusters"""
   # Perform hierarchical clustering
    Z = linkage(embeddings, method=method, metric=metric)

    # Define the best number of clusters
    k_best1 = 3
    k_best2 = 5

    # Get the clusters for k_best1 and k_best2
    clusters_hier_kbest1 = fcluster(Z, t=k_best1, criterion='maxclust')
    clusters_hier_kbest2 = fcluster(Z, t=k_best2, criterion='maxclust')

    # Print words for each cluster for k_best1
    print(f"\nWords grouped into {k_best1} clusters:")
    for cluster in range(1, k_best1 + 1):
        cluster_words = [words[i] for i in range(len(words)) if clusters_hier_kbest1[i] == cluster]
        print(f"Cluster {cluster}: {', '.join(cluster_words)}")

    # Print words for each cluster for k_best2
    print(f"\nWords grouped into {k_best2} clusters:")
    for cluster in range(1, k_best2 + 1):
        cluster_words = [words[i] for i in range(len(words)) if clusters_hier_kbest2[i] == cluster]
        print(f"Cluster {cluster}: {', '.join(cluster_words)}")

    # Plot the clusters
    plt.figure(figsize=(25, 20))
    plt.scatter(transformed_data[:, 0], transformed_data[:, 1], c=clusters_hier_kbest2, cmap='viridis', alpha=0.7, s=15)
    # Optionally, add labels to points
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=10, alpha=0.7)
    plt.title(f'Hierarchical Clustering on 512D Word Embeddings - {method} - {metric}')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster Label')
    plt.savefig(f'../2/figures/hierarchical_clustering/5_clusters.png')



    
