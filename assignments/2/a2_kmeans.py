import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.k_means.k_means import KMeansClustering

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

def run_kmeans_on_toy_dataset():
    # Read csv file containing (x,y,color) and convert into df
    df = pd.read_csv('../../data/external/data.csv', header=None)

    # Create copy with original clusters(colors)
    df_original = df.copy()
    df_original = df.values[1:]
    df_original = df_original.astype(np.float32)    

    # Make numpy array out of data converting all data points to numbers
    df_copy = df.copy()
    df_copy = df.values[1:,:2]
    df_copy = df_copy.astype(np.float32)

    # Apply KMeansClustering to the data
    k = 3
    kmeans = KMeansClustering(k)
    kmeans.fit(df_copy)
    predictions = kmeans.predict(df_copy)

    # Reshape predictions to be a column
    predictions = predictions.reshape((predictions.shape[0], 1))

    # Concatenate the predictions to the original data
    df_copy = np.concatenate((df_copy, predictions), axis=1)

    # Save the clustered data to a csv file
    df_copy = pd.DataFrame(df_copy)
    df_copy.to_csv('../../data/processed/clustered_data.csv', index=False)

    # Convert to dataframe for ease of plotting
    df_original = pd.DataFrame(df_original)

    # Visualize old and new data in one figure as separate subplots
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].scatter(df_original[0], df_original[1], c=df_original[2])
    axs[0].set_title('Original Data')
    axs[0].set_xlabel('X')
    axs[0].set_ylabel('Y')

    axs[1].scatter(df_copy[0], df_copy[1], c=df_copy[2])
    axs[1].set_title('Clustered Data')
    axs[1].set_xlabel('X')
    axs[1].set_ylabel('Y')
    plt.savefig('../2/figures/clustered_data.png')
    plt.show()

def find_elbow_point():
    """Find the elbow point of kmeans clustering using WCSS as cost function for word_embeddings.feather"""
    # Create a list to store the cost for each k
    costs = []

    # Apply KMeansClustering to the data for k = 1 to 15
    for k in range(1, 15):
        kmeans = KMeansClustering(k)
        kmeans.fit(embeddings)
        cost = kmeans.getCost(embeddings)
        costs.append(cost)

    # Plot the costs against the number of clusters with dots for each value
    plt.plot(range(1, 15), costs, marker='o')
    plt.title('Elbow Point')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.savefig('../2/figures/elbow_point.png')
    plt.show()

def kmeans_using_elbow_point(elbow_point):
    """Apply KMeansClustering to word_embeddings.feather using the elbow point as k"""
    # Apply KMeansClustering to the data for k = 6
    kmeans = KMeansClustering(elbow_point)
    kmeans.fit(embeddings)
    predictions = kmeans.predict(embeddings)

kmeans_using_elbow_point(6)