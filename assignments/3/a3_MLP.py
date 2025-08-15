import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
import os

import seaborn as sns

import wandb
from itertools import product

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.MLP.MLP import MLPClassifier
from performance_measures.metrics import Metrics

# Prepocessing
# Load the data
data_orig = pd.read_csv('../../data/external/WineQT.csv')

def find_mean_min_max_std():
# Describe the dataset using mean, standard deviation, min, and max values for all attributes
    mean = []
    min = []
    max = []
    std = []
    for col in data_orig.columns:
        mean.append(data_orig[col].mean())
        min.append(data_orig[col].min())
        max.append(data_orig[col].max())
        std.append(data_orig[col].std())
    # Print vlaues with column names as a table
    print(f'{"Column Name":<20} {"Mean":<10} {"Min":<10} {"Max":<10} {"Std":<10}')
    for i in range(len(data_orig.columns)):
        print(f'{data_orig.columns[i]:<20} {mean[i]:<10.2f} {min[i]:<10.2f} {max[i]:<10.2f} {std[i]:<10.2f}')
    return mean, min, max, std

def plot_graphs_to_show_distrubution():
    # Plot histograms for all attributes in one figure
    plt.figure(figsize=(10, 8))
    for i in range(len(data_orig.columns) - 1):
        plt.subplot(4, 3, i + 1)
        sns.violinplot(y=data_orig[data_orig.columns[i]], ax=plt.gca())  # Creating violin plot
        plt.title(data_orig.columns[i])
    plt.tight_layout()
    plt.savefig('figures/data_distribution.png')

def plot_distribution_of_quality():
    # Plot the distribution of 'quality' column
    plt.figure(figsize=(8, 6))
    sns.countplot(x='quality', data=data_orig, palette='viridis')  # Create countplot
    plt.title('Distribution of quality')  # Set title
    plt.xlabel('Quality')  # Set x-label
    plt.ylabel('Count')  # Set y-label
    plt.savefig('figures/quality_distribution.png')  # Save plot as image

def preprocess_data_wine():    
    # Drop Id column
    data_orig.drop('Id', axis=1, inplace=True)

    # Handle missing or inconsistent data

    # Using SimpleImputer to fill missing values with the mean of the column
    imputer = SimpleImputer(strategy='mean')
    data_imputed = pd.DataFrame(imputer.fit_transform(data_orig), columns=data_orig.columns)

    # Separate features and target column
    features = data_imputed.drop('quality', axis=1)
    target = data_imputed['quality']

    # Standardize the features (mean=0, std=1)
    scaler_standard = StandardScaler()
    features_standardized = pd.DataFrame(scaler_standard.fit_transform(features), columns=features.columns)

    # Normalize the features (scale between 0 and 1)
    scaler_normalize = MinMaxScaler()
    features_normalized = pd.DataFrame(scaler_normalize.fit_transform(features_standardized), columns=features.columns)
    
    # Combine the normalized features with the target column and id column
    processed_data = pd.concat([features_normalized, target], axis=1)

    # Write processed to csv
    processed_data.to_csv('../../data/processed/wine_processed_data.csv', index=False)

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

# Load the data from wine_processed.csv
df = pd.read_csv('../../data/processed/wine_processed_data.csv')

# Split the data into X and y
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Convert values in y to integer
y = y.astype(int)
y = y - 3

# One-hot encode the labels
num_classes = len(np.unique(y))
y = one_hot_encoding(y, num_classes)

def MLP_on_Wine_Quality_dataset():
    # Split the data into training, validation and testing sets without any external libraries in ratio 80:10:10
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Initialize the MLPClassifier with the following parameters
    mlp = MLPClassifier(layers=[11, 16, 6], activation='relu', optimizer='sgd', learning_rate=0.01, epochs=100, early_stopping=True,random_state=42,print_cost_interval=10, batch_size=32)
    mlp.fit(x_train, y_train, x_val, y_val)

    predictions = mlp.predict(x_test) + 3
    y_test = np.argmax(y_test, axis=1) + 3

    metrics = Metrics(y_test, predictions)
    accuracy = metrics.accuracy()
    print(f"Accuracy: {accuracy}")
    
def hyperparameter_tuning():
    # Define the sweep configuration
    sweep_config = {
        'method': 'grid',  # You can also use 'random' or 'bayes'
        'metric': {
            'name': 'accuracy',  # Optimize for accuracy
            'goal': 'maximize'   # Maximize accuracy
        },
        'parameters': {
            'epochs': {
                'values': [100, 1000]
            },
            'learning_rate': {
                'values': [0.01, 0.1]
            },
            'layers': {
                'values': [[11, 16, 6], [11, 64, 32, 6], [11, 16, 32, 16, 6]]
            },
            'activation': {
                'values': ['relu', 'sigmoid', 'tanh']
            },
            'optimizer': {
                'values': ['sgd', 'batch_gd', 'mini_batch_gd']
            }
        }
    }

    # Initialize the sweep
    sweep_id = wandb.sweep(sweep_config, project="MLP_Hyperparameter_Tuning_Single_Label")

    # Define the function that will be run by each agent
    def train_model():
        # Initialize wandb run (each configuration will be logged in W&B)
        wandb.init()
        # Get hyperparameters from sweep
        config = wandb.config
        print(f"Running with config: {config}")
        wandb.run.name = f"{config['optimizer']}_{config['activation']}_{len(config['layers'])}_{config['learning_rate']}_{config['epochs']}"

        # Your existing training setup
        x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

        # Initialize the MLP model with parameters from the W&B sweep config
        model = MLPClassifier(layers=config['layers'], 
                            activation=config['activation'], 
                            optimizer=config['optimizer'], 
                            learning_rate=config['learning_rate'], 
                            epochs=config['epochs'], 
                            early_stopping=True, 
                            random_state=42, 
                            print_cost_interval=100, 
                            wandb_log=True)

        # Fit the model
        costs = model.fit(x_train, y_train, x_val, y_val)

        # Make predictions
        predictions = model.predict(x_val) + 3
        y_val_for_metrics = np.argmax(y_val, axis=1) + 3

        # Calculate metrics
        metric_obj = Metrics(y_val_for_metrics, predictions)
        accuracy = metric_obj.accuracy()
        precision = metric_obj.precision_macro()
        recall = metric_obj.recall_macro()
        f1 = metric_obj.f1_score_macro()

        # Log metrics to W&B
        wandb.log({
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })

        # Finish the W&B run
        wandb.finish()

    # Run the sweep using the sweep ID
    wandb.agent(sweep_id, function=train_model)

def get_best_model():
    df = pd.read_csv('wandb_results/wandb_single_label_results.csv')
    df = df.drop(columns=['State','Notes','User','Tags','Created','Runtime','Sweep','batch_size','method','metric.goal','metric.name','parameters.activations',"parameters.batch_sizes","parameters.epochss","parameters.layerss","parameters.learning_rates","parameters.optimizers"],axis=1)
    
    # Sort the dataframe by accuracy
    df = df.sort_values(by='accuracy', ascending=False)

    # Write to csv file
    df.to_csv('wandb_results/final_single_label.csv', index=False)

def run_best_model_on_test():
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Initialize the MLP model with parameters from the W&B sweep config
    model = MLPClassifier(layers=[11, 16, 6], 
                        activation='sigmoid', 
                        optimizer='sgd', 
                        learning_rate=0.1, 
                        epochs=100, 
                        early_stopping=True, 
                        random_state=42, 
                        print_cost_interval=10, 
                        wandb_log=False)
    
    model.fit(x_train, y_train, x_val, y_val)
    predictions = model.predict(x_test) + 3
    y_test = np.argmax(y_test, axis=1) + 3

    metrics = Metrics(y_test, predictions)
    accuracy = metrics.accuracy()
    f1 = metrics.f1_score_macro()
    precision = metrics.precision_macro()
    recall = metrics.recall_macro()

    print(f"Accuracy: {accuracy}")
    print(f"F1 Score: {f1}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")

def analyse_activation_effect():
    """Select four activation functions and vary only these functions while keeping other hyperparameters 
    constant. Plot the loss versus the number of epochs for each activation function on a single graph"""

    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)
    activations = ['relu', 'sigmoid', 'tanh', 'linear']

    plt.figure(figsize=(10, 6))
    for activation in activations:
        mlp = MLPClassifier(layers=[11, 16, 6], 
                            activation=activation, 
                            optimizer='sgd', 
                            learning_rate=0.1, 
                            epochs=100, 
                            early_stopping=True,
                            random_state=42,
                            print_cost_interval=10, 
                            batch_size=32)
        costs = mlp.fit(x_train, y_train, x_val, y_val)
        plt.plot(costs, label=activation)

    plt.title('Effect of Activation Functions on Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def analyse_lr_effect():
    """Select four learning rates and vary only these functions while keeping other hyperparameters 
    constant. Plot the loss versus the number of epochs for each learning rate on a single graph"""

    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)
    learning_rates = [0.001, 0.01, 0.1, 1]

    plt.figure(figsize=(10, 6))
    for lr in learning_rates:
        mlp = MLPClassifier(layers=[11, 16, 6], 
                            activation='sigmoid', 
                            optimizer='sgd', 
                            learning_rate=lr, 
                            epochs=100, 
                            early_stopping=True,
                            random_state=42,
                            print_cost_interval=10, 
                            batch_size=32)
        costs = mlp.fit(x_train, y_train, x_val, y_val)
        plt.plot(costs, label=lr)

    plt.title('Effect of Learning Rates on Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def analyse_batch_size_effect():
    """Select four batch sizes and vary only these functions while keeping other hyperparameters 
    constant. Plot the loss versus the number of epochs for each batch size on a single graph"""

    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)
    batch_sizes = [16, 32, 64, 128]

    plt.figure(figsize=(10, 6))
    for batch_size in batch_sizes:
        mlp = MLPClassifier(layers=[11, 16, 6], 
                            activation='sigmoid', 
                            optimizer='mini_batch_gd', 
                            learning_rate=0.1, 
                            epochs=100, 
                            early_stopping=True,
                            random_state=42,
                            print_cost_interval=10, 
                            batch_size=batch_size)
        costs = mlp.fit(x_train, y_train, x_val, y_val)
        plt.plot(costs, label=batch_size)

    plt.title('Effect of Batch Sizes on Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

