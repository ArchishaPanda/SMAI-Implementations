import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.MLP.MLP import MLPClassifier
from performance_measures.metrics import Metrics

def one_hot_encoding(labels,num_classes):
    """One-hot encode the labels"""
    one_hot_labels = np.zeros((len(labels), num_classes))
    one_hot_labels[np.arange(len(labels)), labels] = 1
    return one_hot_labels

def split_to_train_val_test(X,y):
    """Split the reduced data into train, val and test sets"""
    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1
    
    # Calculate the number of samples for each split
    total_samples = len(X)
    train_end = int(train_ratio * total_samples)
    val_end = train_end + int(val_ratio * total_samples)
    
    # Split the data
    x_train = X[:train_end]
    x_val = X[train_end:val_end]
    x_test = X[val_end:]

    y_train = y[:train_end]
    y_val = y[train_end:val_end]
    y_test = y[val_end:]

    return x_train, x_val, x_test, y_train, y_val, y_test

# Load the data
data = pd.read_csv('../../data/interim/knn/pre_processed.csv')

# Split data into X and y
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# One hot encode encode track_genre column
y = one_hot_encoding(y, 114)

# Shuffle and split the data into train, val and test sets
np.random.seed(42)
shuffle_indices = np.random.permutation(len(X))
X = X[shuffle_indices][:10000,:]
y = y[shuffle_indices][:10000,:]

print("Hello from a3_MLP_Spotify.py")

# Run MLP model
def MLP_on_spotify():
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    model = MLPClassifier(layers=[15, 256, 114], 
                            activation='tanh', 
                            optimizer='sgd', 
                            learning_rate=0.1, 
                            epochs=50, 
                            early_stopping=False, 
                            random_state=42, 
                            print_cost_interval=10, 
                            wandb_log=False,
                            batch_size=256)

    model.fit(x_train, y_train, x_val, y_val)

    predictions = model.predict(x_test)
    y_test = np.argmax(y_test, axis=1)

    # Calculate the metrics
    metrics = Metrics(y_test, predictions)
    accuracy = metrics.accuracy()
    precision = metrics.precision_macro()
    recall = metrics.recall_macro()
    f1 = metrics.f1_score_macro()

    print(f'Accuracy: {accuracy}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1: {f1}')

    # Print hperparameters
    print(f"Layers: {model.layers}")
    print(f"Activation: {model.activation}")
    print(f"Optimizer: {model.optimizer}")
    print(f"Learning Rate: {model.learning_rate}")
    print(f"Epochs: {model.epochs}")
    print(f"Early Stopping: {model.early_stopping}")
    print(f"Batch Size: {model.batch_size}")

MLP_on_spotify()