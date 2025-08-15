import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.KDE.kde import KDE
from models.gmm.gmm import GMM

def generate_synthetic_data():
    # Parameters for the larger, diffused cluster
    large_circle_radius = 2.5
    large_circle_points = 3000
    large_circle_noise = 0.5
    
    # Generate points for the large cluster
    angles_large = np.random.uniform(0, 2 * np.pi, large_circle_points)
    radii_large = large_circle_radius * np.sqrt(np.random.uniform(0, 1, large_circle_points))
    x_large = radii_large * np.cos(angles_large) + np.random.normal(0, large_circle_noise, large_circle_points)
    y_large = radii_large * np.sin(angles_large) + np.random.normal(0, large_circle_noise, large_circle_points)
    
    # Parameters for the smaller, denser cluster
    small_circle_radius = 0.5
    small_circle_points = 500
    small_circle_noise = 0.1
    
    # Generate points for the smaller cluster, slightly offset
    angles_small = np.random.uniform(0, 2 * np.pi, small_circle_points)
    radii_small = small_circle_radius * np.sqrt(np.random.uniform(0, 1, small_circle_points))
    x_small = radii_small * np.cos(angles_small) + np.random.normal(0, small_circle_noise, small_circle_points) + 1
    y_small = radii_small * np.sin(angles_small) + np.random.normal(0, small_circle_noise, small_circle_points) + 1
    
    # Combine data for visualization
    x_data = np.concatenate([x_large, x_small])
    y_data = np.concatenate([y_large, y_small])
    
    # Plot the synthetic dataset
    plt.figure(figsize=(8, 8))
    plt.scatter(x_large, y_large, color='black', s=1, alpha=0.5, label="Large Diffused Cluster")
    plt.scatter(x_small, y_small, color='black', s=1, alpha=0.7, label="Small Dense Cluster")
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.title("Synthetic Dataset with Overlapping Density Regions")
    plt.grid(True)
    plt.show()
    
    return np.vstack((x_data, y_data)).T  # Return as Nx2 array for further use

# Generate and plot the synthetic dataset
synthetic_data = generate_synthetic_data()

def kde_on_synthetic_data():
    # Fit a KDE model to the synthetic data
    kde = KDE(kernel='gaussian', bandwidth=0.5)
    kde.fit(synthetic_data)

    # Visualize the KDE model
    kde.visualize(x_range=(-4, 4), y_range=(-4, 4), resolution=100)

def gmm_on_synthetic_data(n_components=2):
    # Fit a GMM model to the synthetic data
    gmm = GMM(n_clusters=n_components, max_iters=100)
    gmm.fit(synthetic_data)
    responsibilities = gmm.getMembership()

    # Assign each point to the cluster with the highest responsibility
    labels = np.argmax(responsibilities, axis=1)

    # Plot the results
    plt.figure(figsize=(14, 6))

    # Create a scatter plot for each component
    # Randomly select colors for each cluster
    colors = colormaps.get_cmap("viridis")(np.linspace(0, 1, n_components))
    plt.scatter(synthetic_data[:, 0], synthetic_data[:, 1], c=[colors[label] for label in labels], s=50, marker='o', edgecolor='k')
    plt.title('GMM Clustering on Synthetic Dataset')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')

    # Plot the Gaussian means as stars
    means = gmm.getParams()['means']
    plt.scatter(means[:, 0], means[:, 1], c='red', s=150, marker='*', edgecolor='k', label='Centroids')

    # Show plot
    plt.show()

gmm_on_synthetic_data(3)
