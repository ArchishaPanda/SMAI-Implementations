import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import time

import re
import heapq

# For default sklearn module
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.knn import knn
from performance_measures import metrics

def load_data(path_to_train_csv,path_to_test_csv,path_to_val_csv):
    train_df = pd.read_csv(path_to_train_csv)
    test_df = pd.read_csv(path_to_test_csv)
    val_df = pd.read_csv(path_to_val_csv)

    X_train = train_df.iloc[:,:-1].to_numpy()
    y_train = train_df['track_genre'].to_numpy()

    X_test = test_df.iloc[:,:-1].to_numpy()
    y_true = test_df['track_genre'].to_numpy()

    X_val = val_df.iloc[:,:-1].to_numpy()
    y_val = val_df['track_genre'].to_numpy()

    return [X_train,y_train,X_test,y_true,X_val,y_val]

def initial_knn(k,distance_metric, X_train, X_test, y_train, y_test):
    """Function to Run InitialKNN Model """
    knn_object = knn.InitialKNN(k, distance_metric)
    knn_object.fit(X_train, y_train)
    predictions = knn_object.predict(X_test)

    perf_measure = metrics.Metrics(y_test,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    return [accuracy,precision,recall,f1_score]

def optimized_knn(k, distance_metric, batch_size, X_train, X_test, y_train, y_test):
    """Function to Run OptimizedKNN Model """
    knn_object = knn.MostOptimizedKNN(k=k, distance_metric=distance_metric,batch_size=batch_size)
    knn_object.fit(X_train, y_train)
    predictions = knn_object.predict(X_test)

    perf_measure = metrics.Metrics(y_test,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    return [accuracy,precision,recall,f1_score]

def best_knn(X_train, X_test, y_train, y_test):
    """Function to Run BestKNN Model """
    knn_object = knn.MostOptimizedKNN(k = 25, distance_metric='manhattan',batch_size=50)
    knn_object.fit(X_train, y_train)
    predictions = knn_object.predict(X_test)

    perf_measure = metrics.Metrics(y_test,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    return [accuracy,precision,recall,f1_score]

def default_sklearn_knn(k,distance_metric, X_train, X_test, y_train, y_test):
    """Function to Run Defualt sklearnlKNN Model """
    sklearn_knn = KNeighborsClassifier(n_neighbors = k, metric = distance_metric)
    sklearn_knn.fit(X_train, y_train)
    predictions = sklearn_knn.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    return accuracy

def find_best_pair(k_max, output_file='knn_metrics_results.txt'):
    "Function To Compare for various values of {k,distance_metric} and find the best combination"
    k_values = np.arange(1, k_max+1)
    distance_metrics = ['manhattan','euclidean','cosine']

    best_accuracy = 0
    best_pair = (None, None)

    with open(output_file, 'a') as file:  
        for k in k_values:
            for metric in distance_metrics:
                perf_measures = optimized_knn(k,metric,50, X_train, X_val, y_train, y_val)

                print(f"k value: {k}, Distance metric: {metric}\n")
                print(f"Accuracy: {perf_measures[0]:.4f}\n")
                print(f"Precision: {perf_measures[1]:.4f}\n")            
                print(f"Recall: {perf_measures[2]:.4f}\n")            
                print(f"F1 score: {perf_measures[3]:.4f}\n") 
                print("\n") 

                file.write(f"k value: {k}, Distance metric: {metric}\n")
                file.write(f"Accuracy: {perf_measures[0]:.4f}\n")
                file.write(f"Precision: {perf_measures[1]:.4f}\n")            
                file.write(f"Recall: {perf_measures[2]:.4f}\n")            
                file.write(f"F1 score: {perf_measures[3]:.4f}\n") 
                file.write("\n")           

                # Update best pair if accuracy is higher
                if perf_measures[0] > best_accuracy:
                    best_accuracy = perf_measures[0]
                    best_pair = (k, metric)

        file.write(f"Best results obtained using {best_pair}")

def extract_top_10_pairs(file_path):
    "LLM Generated: Function To Print Top 10"
    # List to store tuples of (accuracy, (k, distance_metric))
    accuracy_list = []    
    # Regular expression pattern to match the required lines
    pattern = re.compile(r'k value: (\d+), Distance metric: (\w+)\nAccuracy: ([\d.]+)')
    
    # Read the file
    with open(file_path, 'r') as file:
        content = file.read()
        
        # Find all matches using regex
        matches = pattern.findall(content)
        
        for match in matches:
            k = int(match[0])
            distance_metric = match[1]
            accuracy = float(match[2])
            
            # Append the accuracy and corresponding (k, distance_metric) pair
            accuracy_list.append((accuracy, (k, distance_metric)))
    
    # Get the top 10 entries with the highest accuracy
    top_10 = heapq.nlargest(10, accuracy_list, key=lambda x: x[0])
    
    return top_10

def measure_knn_time(k, distance_metric, X_train, X_test, y_train, y_test, knn_type):
    "Function for Measuring Inference Times of models"
    if knn_type == 'InitialKNN':
        start_time = time.time()
        results = initial_knn(k, distance_metric, X_train, X_test, y_train, y_test)
        end_time = time.time()
    elif knn_type == 'OptimizedKNN':
        start_time = time.time()
        results = optimized_knn(k, distance_metric,50, X_train, X_test, y_train, y_test)
        end_time = time.time()
    elif knn_type == 'BestKNN':
        start_time = time.time()
        results = best_knn(X_train, X_test, y_train, y_test)
        end_time = time.time()
    elif knn_type == 'DefaultKNN':
        start_time = time.time()
        results = default_sklearn_knn(k, distance_metric, X_train, X_test, y_train, y_test)
        end_time = time.time()
    else:
        raise ValueError("Invalid knn model provided")     
        
    elapsed_time = end_time - start_time
    return results, elapsed_time

def plot_k_vs_accuracy():
    "Function For Plotting k vs accuracy for Manhattan Distance Metric"
    k_values = np.arange(1,200,20)
    accuracies = []
    for k in k_values:
        knn_obj = knn.MostOptimizedKNN(k,'manhattan',50)
        knn_obj.fit(X_train, y_train)
        y_pred = knn_obj.predict(X_test)

        eval_knn = metrics.Metrics(y_test,y_pred)
        accuracies.append(eval_knn.accuracy())
    
    plt.figure(figsize=(10,6))
    plt.plot(k_values, accuracies, color='blue', marker='o')
    plt.xlabel('k Values')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs. k Values for Manhattan Distance')
    plt.grid(True)
    plt.savefig("figures/accuracy_vs_k.png")


def inference_vs_time():
    "Function For Plotting Inference vs Time of Various Models"
    k = 3
    distance_metric = 'manhattan'

    model_names = ['Initial KNN', 'Best KNN', 'Optimized KNN', 'Default sklearn KNN']
    initial_time = measure_knn_time(k,distance_metric,X_train,X_test,y_train,y_test,'InitialKNN')
    best_time = measure_knn_time(k,distance_metric,X_train,X_test,y_train,y_test,'BestKNN')
    optimized_time = measure_knn_time(k,distance_metric,X_train,X_test,y_train,y_test,'OptimizedKNN')
    default_time = measure_knn_time(k,distance_metric,X_train,X_test,y_train,y_test,'DefaultKNN')

    inference_times = [initial_time, best_time, optimized_time, default_time]
    plt.figure(figsize=(10, 6))
    plt.bar(model_names, inference_times, color=['blue', 'green', 'red', 'purple'])

    plt.xlabel('KNN Model')
    plt.ylabel('Inference Time (seconds)')
    plt.title('Inference Time Comparison of Different KNN Models')
    plt.grid(True, axis='y')

    plt.savefig("figures/knn_analysis/inference_vs_time.png")

def inference_vs_train_size():
    "Function To Plot Inference Time vs Train Set Size"
    dataset_sizes = np.linspace(0.2, 1.0, 5)

    initial_times = []
    best_times = []
    optimized_times = []
    default_times = [] 

    for size in dataset_sizes:
        # Reduce the size of the training data
        size_index = int(size * len(X_train))
        X_train_subset = X_train[:size_index]
        y_train_subset = y_train[:size_index]
        
        # Measure inference time for the initial KNN model
        start_time = time.time()
        initial_knn(3,'manhattan',X_train_subset,X_test,y_train_subset,y_test)
        initial_times.append(time.time() - start_time)

        # Measure inference time for the best KNN model
        start_time = time.time()
        best_knn(X_train_subset,X_test,y_train_subset,y_test)
        best_times.append(time.time() - start_time)

        # Measure inference time for the most optimized KNN model
        start_time = time.time()
        optimized_knn(3,'manhattan',50,X_train_subset,X_test,y_train_subset,y_test)        
        optimized_times.append(time.time() - start_time)

        # Measure inference time for the default sklearn KNN model
        start_time = time.time()
        default_sklearn_knn(3,'manhattan',X_train_subset,X_test,y_train_subset,y_test)
        default_times.append(time.time() - start_time)
    
    # Plot inference time vs size
    plt.figure(figsize=(10, 6))
    plt.plot(dataset_sizes * len(X_train), initial_times, marker='o', linestyle='-', color='blue', label='Initial KNN')
    plt.plot(dataset_sizes * len(X_train), best_times, marker='o', linestyle='-', color='green', label='Best KNN')
    plt.plot(dataset_sizes * len(X_train), optimized_times, marker='o', linestyle='-', color='red', label='Optimized KNN')
    plt.plot(dataset_sizes * len(X_train), default_times, marker='o', linestyle='-', color='orange', label='Default Sklearn KNN')
    
    plt.xlabel('Training Data Size')
    plt.ylabel('Inference Time (seconds)')
    plt.title('Inference Time vs Training Data Size')
    plt.legend()
    plt.grid(True)
    plt.savefig("figures/knn_analysis/inference_vs_train_size")

def run_for_spotify_2():
    "Function That Runs the Model on Second Dataset"
    # X_train, y_train, X_test, y_test, X_val, y_val = load_data("../../data/interim/spotify_2/pre_processed_train.csv","../../data/interim/spotify_2/pre_processed_test.csv","../../data/interim/spotify_2/pre_processed_validate.csv")
    # model = knn.MostOptimizedKNN(3,'manhattan',50)
    model = KNeighborsClassifier(n_neighbors=125,metric='manhattan')
    model.fit(X_train,y_train)
    predictions = model.predict(X_test)

    perf_measure = metrics.Metrics(y_test,predictions)
    accuracy = perf_measure.accuracy()
    precision = perf_measure.precision_macro()
    recall = perf_measure.recall_macro()
    f1_score = perf_measure.f1_score_macro()

    print(accuracy,precision,recall,f1_score)


combined_path = "../../data/interim/spotify_2/pre_processed_combined.csv"

def split_csv(train_ratio=0.8, val_ratio=0.10, test_ratio=0.10):
    output_dir = "../../data/interim/spotify_2"
    # Read the CSV file
    df = pd.read_csv(combined_path)
    
    # Calculate the number of samples for each split
    total_samples = len(df)
    train_end = int(train_ratio * total_samples)
    val_end = train_end + int(val_ratio * total_samples)
    
    # Split the data
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    # Save the splits to CSV files
    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    val_df.to_csv(f'{output_dir}/val.csv', index=False)
    test_df.to_csv(f'{output_dir}/test.csv', index=False)
    
    print(f"Data split into {len(train_df)} train samples, {len(val_df)} val samples, and {len(test_df)} test samples.")
    print(f"Files saved in '{output_dir}' directory.")

split_csv()
X_train, y_train, X_test, y_test, X_val, y_val = load_data("../../data/interim/spotify_2/train.csv","../../data/interim/spotify_2/test.csv","../../data/interim/spotify_2/val.csv")
run_for_spotify_2()


