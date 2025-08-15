import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.pca.pca import PCA
import matplotlib.pyplot as plt
import pandas as pd 
import numpy as np

# Read the word_embeddings.feather file
df = pd.read_feather('../../data/external/word_embeddings.feather')
embeddings = np.array(df['vit'].tolist())
words = df['words'].tolist()

def pca_to_transform_data_2d():
    """Apply PCA to the word_embeddings.feather file to reduce the dimensions of the data"""
    # Apply PCA to the data
    pca = PCA(n_components=2)
    pca.fit(embeddings)
    transformed_data = pca.transform(embeddings)
    print("Does PCA work correctly?", pca.checkPCA(embeddings))
    print("Reconstruction Error: ",pca.reconstruction_error(embeddings))

    # Plotting results in 2D
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.scatter(transformed_data[:, 0], transformed_data[:, 1], s=15)
    ax.set_title('PCA Transformation')
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    plt.savefig('../2/figures/pca_transformation_2d.png')

    # Optionally, annotate the plot with words
    for i, word in enumerate(words):
        plt.annotate(word, (transformed_data[i, 0], transformed_data[i, 1]), fontsize=5, alpha=0.7)
    plt.title('PCA Visualization on Word Embeddings')
    plt.savefig('../2/figures/pca_2d_with_words.png')


def pca_to_transform_data_3d():
    """Apply PCA to the word_embeddings.feather file to reduce the dimensions of the data"""
    # Apply PCA to the data
    pca = PCA(n_components=3)
    pca.fit(embeddings)
    transformed_data = pca.transform(embeddings)
    print("Does PCA work correctly?", pca.checkPCA(embeddings))
    print("Reconstruction Error: ",pca.reconstruction_error(embeddings))

    # Plotting result in 3D
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(transformed_data[:, 0], transformed_data[:, 1], transformed_data[:, 2], s=15)
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_zlabel('Principal Component 3')
    plt.title('PCA Transformation')
    plt.savefig('../2/figures/pca_transformation_3d.png')
    
    # Optionally, annotate the plot with words
    for i, word in enumerate(words):
        ax.text(transformed_data[i, 0], transformed_data[i, 1], transformed_data[i, 2], word, fontsize=5, alpha=0.7)
    plt.title('PCA Visualization on Word Embeddings')
    plt.savefig('../2/figures/pca_3d_with_words.png')

pca_to_transform_data_3d()