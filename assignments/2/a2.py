import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

#########################################################################################################

# Part 3
from a2_kmeans import (
    run_kmeans_on_toy_dataset,
    find_elbow_point,
    kmeans_using_elbow_point
)

# Implement kmeans class
run_kmeans_on_toy_dataset()

# Use elbow method to find optimal clusters
find_elbow_point()

# Run kmeans using optimal clusters
kmeans_using_elbow_point()

#########################################################################################################

# Part 4
from a2_gmm import (
    gmm_on_toy_dataset,
    gmm_on_embeddings,
    gmm_on_embeddings_sklearn,
    find_optimal_clusters_gmm,
    perform_gmm_on_embedding
)

# Implement GMM class
gmm_on_toy_dataset()

# Optimal clusters for 512 dimensions
gmm_on_embeddings()
gmm_on_embeddings_sklearn()
find_optimal_clusters_gmm()
perform_gmm_on_embedding()

#########################################################################################################

# Part 5
from a2_pca import (
    pca_to_transform_data_2d,
    pca_to_transform_data_3d
)

# Perform Dimensionality Reduction using PCA
pca_to_transform_data_2d()
pca_to_transform_data_3d()

#########################################################################################################

# Part 6
from a2_pca_clustering import (
    kmeans_from_2D_vis,
    scree_plot,
    optimal_clusters_kmeans_for_reduced_data,
    perform_kmeans_on_reduced_data,
    gmm_on_embeddings_data_3_clusters,
    optimal_clusters_gmm_for_reduced_data,
    apply_gmm_to_reduced_using_optimal
)

# K-means Clustering Based on 2D Visualization
kmeans_from_2D_vis()

# Scree Plot
scree_plot()

# Optimal Clusters for Reduced Data
optimal_clusters_kmeans_for_reduced_data()

# kmeans on reduced data
perform_kmeans_on_reduced_data()

# GMM Clustering Based on 2D Visualization
gmm_on_embeddings_data_3_clusters()

# Optimal Clusters for Reduced Data
optimal_clusters_gmm_for_reduced_data()

# GMM on Reduced Data
apply_gmm_to_reduced_using_optimal()

#########################################################################################################

# Part 7
from a2_cluster_analysis import (
    kmeans_on_512D_embeddings,
    kmeans_based_on_2D_vis,
    kmeans_on_5D_embeddings,
    gmm_on_512D_data,
    gmm_on_2D_data,
    gmm_on_5D_data,
    kmeans_on_512D_embeddings_5_clusters
)

# Part 1
kmeans_on_512D_embeddings()
kmeans_based_on_2D_vis()
kmeans_on_5D_embeddings()

# Part 2
gmm_on_512D_data()
gmm_on_2D_data()
gmm_on_5D_data()

# Part 3
kmeans_on_512D_embeddings_5_clusters()
gmm_on_5D_data()

#########################################################################################################

# Part 8
from a2_hierarchical import (
    hierarchical_clustering,
    metric_method_analysis,
    cluster_analysis
)

# Hierarchical Clustering
hierarchical_clustering('ward', 'euclidean')

# Metric Method Analysis
metric_method_analysis()

# Cluster Analysis
cluster_analysis('ward', 'euclidean')

#########################################################################################################

# Part 9
from a2_pca_knn import (
    generate_scree_plot_for_spotify,
    knn_on_10D_embeddings,
    knn_on_4D_embeddings,
    knn_on_complete_embeddings,
    plot_inference_times
)

# Scree Plot for Spotify Data
generate_scree_plot_for_spotify()

# KNN on 10D Embeddings
knn_on_10D_embeddings()

# KNN on 4D Embeddings
knn_on_4D_embeddings()

# KNN on Complete Embeddings
knn_on_complete_embeddings()

# Plot Inference Times
plot_inference_times()

#########################################################################################################






