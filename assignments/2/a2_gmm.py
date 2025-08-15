import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
from models.gmm.gmm import GMM
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from sklearn.mixture import GaussianMixture

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

# Print maximum and minimum value in embeddings
resize_to_ndim = 512

def gmm_on_toy_dataset():
    # Read csv file containing (x,y,color) and convert into df
    df = pd.read_csv('../../data/external/data.csv', header=None)

    # Create copy with original clusters(colors)
    df_original = df.copy()
    df_original = df.values[1:]
    df_original = df_original.astype(np.float32) 

    # Make numpy array out of data convverting all data points to numbers
    df_copy = df.copy()
    df_copy = df.values[1:,:2]
    df_copy = df_copy.astype(np.float32)

    gmm = GMM(n_clusters=3)
    gmm.fit(df_copy)
    responsibilities = gmm.getMembership()

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)
    print("The log likelihood of the data is: ", gmm.getLogLikelihood()/df_copy.shape[0])

    # Plot the results
    plt.figure(figsize=(14, 6))

    plt.subplot(1,2,1)
    plt.scatter(df_original[:,0], df_original[:,1], c=df_original[:,2])
    plt.title('Original Data')
    plt.xlabel('X')
    plt.ylabel('Y')

    plt.subplot(1,2,2)
    # Create a scatter plot for each component
    colors = ListedColormap(['#FF6347', '#4682B4', '#32CD32'])  # Custom colors for each cluster
    plt.scatter(df_copy[:, 0], df_copy[:, 1], c=labels, cmap=colors, s=50, marker='o', edgecolor='k')

    # Plot the Gaussian means as stars
    means = gmm.getParams()['means']
    plt.scatter(means[:, 0], means[:, 1], c='yellow', s=150, marker='*', edgecolor='k', label='Centroids')

    # Add labels and title
    plt.title('GMM Clustering on Toy Dataset')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.legend()
    
    # Show plot
    plt.savefig("../2/figures/gmm_toy_dataset.png")

def sklearn_gmm_on_toy_dataset():
    """Function to apply GMM on toy dataset using sklearn"""
    # Read csv file containing (x,y,color) and convert into df
    df = pd.read_csv('../../data/external/data.csv', header=None)

    # Create copy with original clusters(colors)
    df_original = df.copy()
    df_original = df.values[1:]
    df_original = df_original.astype(np.float32) 

    # Make numpy array out of data convverting all data points to numbers
    df_copy = df.copy()
    df_copy = df.values[1:,:2]
    df_copy = df_copy.astype(np.float32)

    gmm = GaussianMixture(n_components=3)
    gmm.fit(df_copy)
    responsibilities = gmm.predict_proba(df_copy)

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)
    print("The log likelihood of the data sklearn is: ", gmm.score(df_copy))

    # Plot the results
    plt.figure(figsize=(14, 6))

    plt.subplot(1,2,1)
    plt.scatter(df_original[:,0], df_original[:,1], c=df_original[:,2])
    plt.title('Original Data')
    plt.xlabel('X')
    plt.ylabel('Y')

    plt.subplot(1,2,2)
    # Create a scatter plot for each component
    colors = ListedColormap(['#FF6347', '#4682B4', '#32CD32'])  # Custom colors for each cluster
    plt.scatter(df_copy[:, 0], df_copy[:, 1], c=labels, cmap=colors, s=50, marker='o', edgecolor='k')

    # Plot the Gaussian means as stars
    means = gmm.means_
    plt.scatter(means[:, 0], means[:, 1], c='yellow', s=150, marker='*', edgecolor='k', label='Centroids')

    # Add labels and title
    plt.title('GMM Clustering on Toy Dataset')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.legend()
    
    # Show plot
    plt.savefig("../2/figures/gmm_toy_dataset_sklearn.png")

def gmm_on_embeddings():
    """Function to apply GMM on word_embeddings.feather"""
    # Apply GMM to the data
    gmm = GMM(n_clusters=3)
    embeddings_resized = embeddings[:,:resize_to_ndim]
    gmm.fit(embeddings_resized)

    responsibilities = gmm.getMembership()

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)   
    likelihood = gmm.getLogLikelihood() / embeddings_resized.shape[0]
    print("The log likelihood of the data is: ", likelihood)

def gmm_on_embeddings_sklearn():
    """Function to apply GMM on word_embeddings.feather using sklearn"""
    # Apply GMM to the data
    gmm = GaussianMixture(n_components=3)
    embeddings_resized = embeddings[:,:resize_to_ndim]
    gmm.fit(embeddings_resized)
    responsibilities = gmm.predict_proba(embeddings_resized)

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)  
    likelihood = gmm.score(embeddings_resized)
    print("The log likelihood acc to sklearn of the data is: ", likelihood)

def find_optimal_clusters_for_toys_dataset_sklearn():
    """Find the optimal number of clusters for toy dataset using the aic and bic method"""
    # Read csv file containing (x,y,color) and convert into df
    df = pd.read_csv('../../data/external/data.csv', header=None)

    # Create copy with original clusters(colors)
    df_original = df.copy()
    df_original = df.values[1:]
    df_original = df_original.astype(np.float32) 

    # Make numpy array out of data convverting all data points to numbers
    df_copy = df.copy()
    df_copy = df.values[1:,:2]
    df_copy = df_copy.astype(np.float32)

    # Create a list to store the aic and bic for each k
    aic_values = []
    bic_values = []
    cluster_range = range(1, 11)

    # Apply GMM to the data for k = 1 to 10
    for k in cluster_range:
        gmm = GaussianMixture(n_components=k)
        gmm.fit(df_copy)

        aic_values.append(gmm.aic(df_copy))
        bic_values.append(gmm.bic(df_copy))

    # Plot the aic and bic against the number of clusters with dots for each value
    plt.plot(cluster_range, aic_values, marker='o', label='AIC',color='red')
    plt.plot(cluster_range, bic_values, marker='o', label='BIC',color='blue')
    plt.title('AIC and BIC for Different Numbers of Clusters')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Criterion Value')
    plt.legend()
    plt.savefig('../2/figures/aic_bic_toy_dataset.png')

def find_optimal_clusters_gmm(max_clusters=10):
    """Find the optimal number of clusters for GMM using the aic and bic method"""
    # Create a list to store the aic and bic for each k
    aic_values = []
    bic_values = []
    cluster_range = range(1, max_clusters + 1)

    # Apply GMM to the data for k = 1 to 50
    for k in cluster_range:
        gmm = GaussianMixture(n_components=k)
        gmm.fit(embeddings)

        aic_values.append(gmm.aic(embeddings))
        bic_values.append(gmm.bic(embeddings))

    # Plot the aic and bic against the number of clusters with dots for each value
    plt.plot(cluster_range, aic_values, marker='o', label='AIC',color='red')
    plt.plot(cluster_range, bic_values, marker='o', label='BIC',color='blue')
    plt.title('AIC and BIC for Different Numbers of Clusters')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Criterion Value')
    plt.legend()
    plt.savefig('../2/figures/aic_bic.png')

def perform_gmm_on_embedding():
    """Function to apply GMM on word_embeddings.feather using sklearn and clusters = 1"""
    # Apply GMM to the data
    gmm = GaussianMixture(n_components=1)
    gmm.fit(embeddings)
    responsibilities = gmm.predict_proba(embeddings)

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1) 
    likelihood = gmm.score(embeddings)
    print("The log likelihood acc to sklearn of the data is: ", likelihood)

gmm_on_embeddings()
