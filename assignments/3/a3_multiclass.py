import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
import os

import wandb

from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import MultiLabelBinarizer

from sklearn.metrics import precision_score, recall_score, f1_score

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.MLP.MLP import MLPClassifierMultiLabel
from performance_measures.metrics import Metrics

def hamming_loss(y_true, y_pred):
    """Calculate the hamming loss"""
    loss = np.mean(y_true != y_pred)
    return loss

def label_encode(column):
    unique_vals = sorted(column.unique())
    label_map = {val: idx for idx, val in enumerate(unique_vals)}
    return column.map(label_map), label_map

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

def preprocess_data_advertisement():
    """Preprocess the advertisement dataset"""
    data = pd.read_csv('../../data/external/advertisement.csv')

    # Find unique labels from labels column in data
    labels = data['labels'].str.split(' ')
    unique_labels = set()
    for label in labels:
        unique_labels.update(label)

    # Label Encoding
    categorical_columns = ['gender','education','married','city','occupation','most bought item']
    for column in categorical_columns:
        data[column], label_map = label_encode(data[column])
    
    # One hot encoding for labels
    mlb = MultiLabelBinarizer()
    labels = mlb.fit_transform(labels)
    labels_df = pd.DataFrame(labels, columns=mlb.classes_)
    data = pd.concat([data, labels_df], axis=1)
    data.drop(columns=['labels'], inplace=True)

    # Normalize all columns
    scaler = MinMaxScaler()
    data.iloc[:, :-8] = scaler.fit_transform(data.iloc[:, :-8])

    # Save the processed data
    data.to_csv('../../data/processed/advertisement_processed.csv', index=False)    

df = pd.read_csv('../../data/processed/advertisement_processed.csv')
X = df.iloc[:, :-8].values
y = df.iloc[:, -8:].values

def MLP_multiclass_on_advertisement():
    X_train, X_val, X_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Initialize the model
    model = MLPClassifierMultiLabel(layers = [10,64, 8],learning_rate=0.01, epochs=1000, batch_size=32, activation='relu', optimizer='mini_batch_gd', early_stopping=True,random_state=42, task='binary',wandb_log=False,print_cost_interval=100)
    model.fit(X_train, y_train, X_val, y_val)

    predictions = (model.predict(X_test))
    print(predictions)

    # Calculate the metrics
    loss = hamming_loss(y_test, predictions)
    print(f'Hamming Loss: {loss}')

    accuracy = 1 - loss
    # Round to 2 decimal places
    accuracy = round(accuracy, 2)
    print(f'Accuracy: {accuracy}')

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
                'values': [[10, 16, 8], [10, 64, 32, 8], [10, 16, 32, 16, 8]]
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
    sweep_id = wandb.sweep(sweep_config, project="MLP_Hyperparameter_Tuning_Multi_Label")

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
        model = MLPClassifierMultiLabel(layers=config['layers'], 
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
        predictions = model.predict(x_val)

        # Calculate metrics
        precision = precision_score(y_val, predictions, average='weighted', zero_division=1)
        recall = recall_score(y_val, predictions, average='weighted',zero_division=1)
        f1 = f1_score(y_val, predictions, average='weighted',zero_division=1)
        loss = hamming_loss(y_val, predictions)
        accuracy = 1 - loss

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
    df = pd.read_csv('wandb_results/wandb_results_multilabel.csv')
    df = df.drop(columns=['State','Agent','Notes','User','Tags','Created','Runtime','Sweep','batch_size','method','metric.goal','metric.name','parameters.activations',"parameters.batch_sizes","parameters.epochss","parameters.layerss","parameters.learning_rates","parameters.optimizers"],axis=1)
    
    # Sort the dataframe by accuracy
    df = df.sort_values(by='accuracy', ascending=False)

    # Write to csv file
    df.to_csv('wandb_results/final_multi_label.csv', index=False)

def best_model_on_test():
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Initialize the model
    model = MLPClassifierMultiLabel(layers = [10, 16, 32, 16, 8],
                                    learning_rate=0.1, 
                                    epochs=100, 
                                    batch_size=32, 
                                    activation='sigmoid', 
                                    optimizer='sgd', 
                                    early_stopping=True,
                                    random_state=42, 
                                    wandb_log=False,
                                    print_cost_interval=10)
    model.fit(x_train, y_train, x_val, y_val)

    predictions = model.predict(x_test)

    # Calculate the metrics
    precision = precision_score(y_test, predictions, average='weighted', zero_division=1)
    recall = recall_score(y_test, predictions, average='weighted',zero_division=1)
    f1 = f1_score(y_test, predictions, average='weighted',zero_division=1)
    loss = hamming_loss(y_val, predictions)
    accuracy = 1 - loss

    print(f'Hamming Loss: {loss}')
    print(f'Accuracy: {accuracy}')
    print(f'Precision: {precision}')
    print(f'Recall: {recall}')
    print(f'F1: {f1}')

    return y_test, predictions

def analyse_class_wise_performance():
    y_true,y_pred = best_model_on_test()
    metrics_calc = []

    for i in range(y_true.shape[1]):
        # Find true positive and true negetives for each class
        tp = np.sum((y_true[:,i] == 1) & (y_pred[:,i] == 1))
        tn = np.sum((y_true[:,i] == 0) & (y_pred[:,i] == 0))
        fp = np.sum((y_true[:,i] == 0) & (y_pred[:,i] == 1))
        fn = np.sum((y_true[:,i] == 1) & (y_pred[:,i] == 0))
        metrics_calc.append((tp,tn,fp,fn))

    print(metrics_calc)
    classes = ['beauty','books','clothing','electronics','food','furniture','home','sports']

    # Caculate accuracy, precision, recall and f1 score for each class
    for i in range(len(metrics_calc)):
        tp, tn, fp, fn = metrics_calc[i]
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0
        precision = tp / (tp + fp) if (tp + fp) != 0 else 0
        recall = tp / (tp + fn) if (tp + fn) != 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
        print(f'{classes[i]}: Accuracy: {accuracy}, Precision: {precision}, Recall: {recall}, F1 Score: {f1}')

