import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.k_means.k_means import KMeansClustering
from models.pca.pca import PCA
from models.gmm.gmm import GMM
from models.knn.knn import BestKNN,MostOptimizedKNN
from performance_measures import metrics
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time

# Read the word_embeddings.feather file 
df = pd.read_csv("../../data/interim/knn/knn_train.csv")

df_spotify = df.copy()
df_spotify = df.values[:,:-1]
df_spotify = df_spotify.astype(np.float32)

def generate_scree_plot_for_spotify():
    """Generate a scree plot to visualize explained variance by components"""
    # Apply PCA to the data
    pca = PCA(n_components=4)
    pca.fit(df_spotify)
    
    if pca.explained_variance is None:
        raise Exception("PCA is not fitted yet. Call the fit() method first.")
    
    # Compute explained variance ratio
    explained_variance_ratio = pca.explained_variance / np.sum(pca.explained_variance)
    
   # Plot the explained variance
    plt.figure(figsize=(8, 6))
    plt.plot(np.arange(1, 16), explained_variance_ratio[:15], color='b',marker='o', linewidth=2)
    plt.xlabel('Principal Components')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Scree Plot')
    plt.grid(True)
    # plt.savefig('../2/figures/scree_plot_spotify.png')
    plt.show()

def reduce_spotify_data_to_10D():
    """Apply PCA to the spotify data to reduce the it to 10D"""
    # Apply PCA to the data
    pca = PCA(n_components=10)
    pca.fit(df_spotify)
    transformed_data = pca.transform(df_spotify)
    return transformed_data

def reduce_spotify_data_to_4D():
    """Apply PCA to the spotify data to reduce the it to 4D"""
    # Apply PCA to the data
    pca = PCA(n_components=4)
    pca.fit(df_spotify)
    transformed_data = pca.transform(df_spotify)
    return transformed_data

def split_to_train_val_test(reduced_data):
    """Split the reduced data into train, val and test sets"""
    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1
    
    # Calculate the number of samples for each split
    total_samples = len(reduced_data)
    train_end = int(train_ratio * total_samples)
    val_end = train_end + int(val_ratio * total_samples)
    
    # Split the data
    x_train = reduced_data[:train_end]
    x_val = reduced_data[train_end:val_end]
    x_test = reduced_data[val_end:]

    y_train = df.values[:,-1][:train_end]
    y_val = df.values[:,-1][train_end:val_end]
    y_test = df.values[:,-1][val_end:]

    return x_train, x_val, x_test, y_train, y_val, y_test

reduced_data_10D = reduce_spotify_data_to_10D()
x_train_10, x_val_10, x_test_10, y_train_10, y_val_10, y_test_10 = split_to_train_val_test(reduced_data_10D)

reduced_data_4D = reduce_spotify_data_to_4D()
x_train_4, x_val_4, x_test_4, y_train_4, y_val_4, y_test_4 = split_to_train_val_test(reduced_data_4D)

x_train, x_val,x_test, y_train, y_val, y_test = split_to_train_val_test(df_spotify)

def knn_on_10D_embeddings():
    """Apply KNN to the 10D PCA-transformed spotify data"""
    # Fit the KNN model
    knn = BestKNN()
    knn.fit(x_train_10, y_train_10)
    predictions = knn.predict(x_val_10)

    perf_measure = metrics.Metrics(y_val_10,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1_score}")

def knn_on_4D_embeddings():
    """Apply KNN to the 4D PCA-transformed spotify data"""
    # Fit the KNN model
    knn = BestKNN()
    knn.fit(x_train_4, y_train_4)
    predictions = knn.predict(x_val_4)

    perf_measure = metrics.Metrics(y_val_4,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1_score}")

def knn_on_complete_embeddings():
    """Apply KNN to the complete spotify data"""
    # Fit the KNN model
    knn = BestKNN()
    knn.fit(x_train, y_train)
    predictions = knn.predict(x_val)

    perf_measure = metrics.Metrics(y_val,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1_score}")

def measure_knn_time(knn_function):
    "Function for Measuring Inference Times of models"
    start_time = time.time()
    knn_function()
    end_time = time.time()   
        
    elapsed_time = end_time - start_time
    return elapsed_time

def plot_inference_times():
    """Plot inference times of model using KNN for both complete and reduced dataset"""    

    # Run the model on the reduced dataset
    reduced_time_4D = measure_knn_time(knn_on_4D_embeddings)
    print("Time for reduced dataset(4D): ",reduced_time_4D)
    
    reduced_time_10D = measure_knn_time(knn_on_10D_embeddings)
    print("Time for reduced dataset(10D): ",reduced_time_10D)

    # Run the model on the complete dataset
    normal_time = measure_knn_time(knn_on_complete_embeddings)
    print("Time for complete dataset: ",normal_time)

    # Plot the inference times
    plt.figure(figsize=(8, 6))
    plt.bar(['Reduced Dataset (4D)','Reduced Dataset (10D)', 'Complete Dataset'], [reduced_time_4D,reduced_time_10D, normal_time], color=['b','g','r'])
    plt.xlabel('Dataset')
    plt.ylabel('Inference Time')
    plt.title('Inference Time of KNN Model')
    plt.savefig('../2/figures/inference_time_knn.png')
    plt.show()

