import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.AutoEncoders.AutoEncoders import AutoEncoder
from models.knn.knn import BestKNN
from performance_measures.metrics import Metrics

import numpy as np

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

data = pd.read_csv('../../data/interim/knn/pre_processed.csv')

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Shuffle the data
np.random.seed(42)
shuffle = np.random.permutation(len(X))
X = X[shuffle]
y = y[shuffle]

def autoencoder_on_spotify():
    # Create autoencoder
    autoencoder = AutoEncoder(input_dim=15, 
                            hidden_layers=[32], 
                            latent_dim=10, 
                            learning_rate=0.01, 
                            epochs=50)
    autoencoder.fit(X)

    # Get the latent representation of the data
    latent = autoencoder.get_latent(X)
    reconstructed = autoencoder.get_reconstructed(X)

    # Split latent into train, val and test sets
    latent_train, latent_val, latent_test, y_train, y_val, y_test = split_to_train_val_test(latent, y)

    # Reconstruction loss
    reconstruction_loss = np.mean((X - reconstructed)**2)
    print(reconstruction_loss)

    # Run knn on the latent representation
    knn = BestKNN()
    knn.fit(latent_train, y_train)
    y_pred = knn.predict(latent_test)

    # Calculate accuracy
    metrics = Metrics(y_test,y_pred)
    accuracy = metrics.accuracy()
    precision = metrics.precision_macro()
    recall = metrics.recall_macro()
    f1_score = metrics.f1_score_macro()

    print(f'Accuracy: {accuracy}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1 Score: {f1_score}')

    # Print autoencoder hyperparameters
    print("Input dimensions: ",autoencoder.input_dim)
    print("Hidden layers: ",autoencoder.hidden_layers)
    print("Latent dimensions: ",autoencoder.latent_dim)
    print("Learning rate: ",autoencoder.learning_rate)
    print("Epochs: ",autoencoder.epochs)

autoencoder_on_spotify()