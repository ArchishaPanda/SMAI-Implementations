import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sys
import os

import wandb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from sklearn.preprocessing import StandardScaler, MinMaxScaler

from models.MLP.MLP import MLPRegression, MLPClassifierMultiLabel
from itertools import product

from sklearn.metrics import r2_score

# Append the path to a1_knn.py for import

data = pd.read_csv('../../data/external/HousingData.csv')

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

def find_mean_min_max_std():
# Describe the dataset using mean, standard deviation, min, and max values for all attributes
    mean = []
    min = []
    max = []
    std = []
    for col in data.columns:
        mean.append(data[col].mean())
        min.append(data[col].min())
        max.append(data[col].max())
        std.append(data[col].std())
    # Print vlaues with column names as a table
    print(f'{"Column Name":<20} {"Mean":<10} {"Min":<10} {"Max":<10} {"Std":<10}')
    for i in range(len(data.columns)):
        print(f'{data.columns[i]:<20} {mean[i]:<10.2f} {min[i]:<10.2f} {max[i]:<10.2f} {std[i]:<10.2f}')
    return mean, min, max, std

def plot_distribution_of_labels():
    plt.figure(figsize=(8, 6))
    sns.histplot(data['MEDV'], bins=20, kde=True, color='blue')
    plt.title('Distribution of Median Values (MEDV)', fontsize=15)
    plt.xlabel('MEDV (Median Value of Homes)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.savefig('figures/housing_data_distribution.png')

def preprocess_data():
    data = pd.read_csv('../../data/external/HousingData.csv')

    # Fill Nan values with the mean of the column
    data.fillna(data.mean(), inplace=True)

    # Normalize data
    scaler = MinMaxScaler()
    data = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)

    # Write to csv
    data.to_csv('../../data/processed/housing_data_processed.csv', index=False)   

def mse(y_true,y_pred):
    return np.mean((y_true - y_pred)**2)

def rmse(y_true,y_pred):
    return np.sqrt(mse(y_true,y_pred))

def r2(y_true,y_pred):
    return r2_score(y_true,y_pred)

def mae(y_true,y_pred):
    return np.mean(np.abs(y_true - y_pred))

def regression_on_housing_data():
    # Load the data from housing_data_processed.csv
    df = pd.read_csv('../../data/processed/housing_data_processed.csv')

    # Split the data into X and y
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # Split the data into training, validation and testing sets
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Initilise MLP Regressor
    mlp = MLPRegression(layers=[x_train.shape[1], 64,32, 1], activation='sigmoid', optimizer='sgd', learning_rate=0.01, epochs=400, batch_size=32, early_stopping=True, random_state=42, print_cost_interval=10, wandb_log=False)
    costs = mlp.fit(x_train, y_train, x_val, y_val)
    predictions = mlp.predict(x_val)

    mse_score = mse(y_val, predictions)
    rmse_score = rmse(y_val, predictions)
    r2_score = r2(y_val, predictions)

    print(f'MSE: {mse_score}')
    print(f'RMSE: {rmse_score}')
    print(f'R2: {r2_score}')
    print(f'MAE: {mae(y_val, predictions)}')

def hyperparameter_tuning():
    # Load the data from housing_data_processed.csv
    df = pd.read_csv('../../data/processed/housing_data_processed.csv')

    # Split the data into X and y
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # Split the data into training, validation and testing sets
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Define the sweep configuration
    sweep_config = {
        'method': 'grid',  # You can also use 'random' or 'bayes'
        'metric': {
            'name': 'mse',  # Optimize for mse
            'goal': 'minimize'   # Minimize mse
        },
        'parameters': {
            'learning_rate': {
                'values': [0.01, 0.1]
            },
            'layers': {
                'values': [[x_train.shape[1], 16, 1], [x_train.shape[1], 64, 32, 1], [x_train.shape[1], 16, 32, 16, 1]]
            },
            'activation': {
                'values': ['relu', 'sigmoid', 'tanh']
            },
            'optimizer': {
                'values': ['sgd', 'batch_gd', 'mini_batch_gd']
            }
        }
    }

    # Initialize a new sweep
    sweep_id = wandb.sweep(sweep_config, project='MLP_Hyperparameter_Tuning_Regression')

    # Define the sweep agent
    def sweep_agent():
        # Initialize wandb
        wandb.init()
        config = wandb.config
        print(f"Running with config: {config}")
        wandb.run.name = f"{config['optimizer']}_{config['activation']}_{len(config['layers'])}_{config['learning_rate']}"

        # Initialize the model
        model = MLPRegression(layers=config['layers'], 
                              learning_rate=config['learning_rate'], 
                              activation=config['activation'], 
                              optimizer=config['optimizer'], 
                              early_stopping=True, 
                              wandb_log=True, 
                              print_cost_interval=10,
                              random_state=42)

        # Fit the model
        costs = model.fit(x_train, y_train, x_val, y_val)

        # Predict
        predictions = model.predict(x_val)

        # Calculate metrics
        mse_score = mse(y_val, predictions)
        rmse_score = rmse(y_val, predictions)
        r2_score = r2(y_val, predictions)

        # Log metrics
        wandb.log({'mse': mse_score, 
                   'rmse': rmse_score, 
                   'r2': r2_score})
        
        # Finish wandb run
        wandb.finish()

    # Run the sweep
    wandb.agent(sweep_id, function=sweep_agent)

def get_best_model():
    df = pd.read_csv('wandb_results/wandb_results_reg.csv')
    df = df.drop(columns=['State','Agent','Notes','User','Tags','Created','Runtime','Sweep','method','metric.goal','metric.name','parameters.activations',"parameters.layerss","parameters.learning_rates","parameters.optimizers"],axis=1)
    
    # Sort the dataframe by accuracy
    df = df.sort_values(by='mse', ascending=True)

    # Write to csv file
    df.to_csv('wandb_results/final_reg.csv', index=False)

df = pd.read_csv('../../data/processed/housing_data_processed.csv')

# Split the data into X and y
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

def best_model_on_test():
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    # Best Model
    best_model = MLPRegression(layers=[13, 16,32,16, 1], 
                               activation='sigmoid', 
                               optimizer='sgd', 
                               learning_rate=0.01, 
                               epochs=100, 
                               batch_size=32, 
                               early_stopping=True, 
                               random_state=42, 
                               print_cost_interval=10, 
                               wandb_log=False)
    
    costs = best_model.fit(x_train, y_train, x_val, y_val)
    predictions = best_model.predict(x_test)

    mse_score = mse(y_test, predictions)
    rmse_score = rmse(y_test, predictions)
    r2_score = r2(y_test, predictions)
    mae_score = mae(y_test, predictions)

    print(f'MSE: {mse_score}')
    print(f'RMSE: {rmse_score}')
    print(f'R2: {r2_score}')
    print(f'MAE: {mae_score}')

    print(predictions)

    # For every datapoint in the test dataset, observe the MSE Loss.
    mse_loss = []
    for i in range(len(y_test)):
        mse_loss.append(round(float(y_test[i] - predictions[i])**2,4))
    
    return mse_loss

def analyse_mse_loss():
    mse_loss = best_model_on_test()

    # Concatenate the mse_loss with the test data (last 10% of total data)
    df = pd.read_csv('../../data/processed/housing_data_processed.csv')

    # Extract last 52
    df = df.iloc[-52:, :]
    df = df.round(2)
    df['MSE Loss'] = mse_loss

    # Sort the dataframe by MSE Loss
    df = df.sort_values(by='MSE Loss', ascending=True)

    # Write to csv file
    df.to_csv('final_reg_mse_loss.csv', index=False)

    # Plot variation of each feature with MSE Loss
    plt.figure(figsize=(15, 10))
    
    for i, col in enumerate(df.columns):
        if col == 'MSE Loss':
            continue
        plt.subplot(3, 5, i+1)
        sns.scatterplot(x=col, y='MSE Loss', data=df)
        plt.title(f'{col} vs MSE Loss', fontsize=12)
        plt.xlabel(col, fontsize=10)
        plt.ylabel('MSE Loss', fontsize=10)

    plt.tight_layout()
    plt.savefig('figures/mse_loss_variation.png')    
    plt.show()

def preprocess_diabetes_dataset():
    # Load the dataset
    df = pd.read_csv('../../data/external/diabetes.csv')
    
    # Normalize the dataset (excluding target if necessary)
    scaler = MinMaxScaler()
    
    # Assuming the last column is the target and we only want to normalize features
    columns = df.columns
    feature_columns = columns[:-1]  # Exclude the target column
    target_column = columns[-1]     # Assuming the last column is the target

    # Normalize only the feature columns
    df[feature_columns] = scaler.fit_transform(df[feature_columns])
    
    # Save the processed data to a new CSV file
    df.to_csv('../../data/processed/diabetes_processed.csv', index=False)

def mse_vs_bce():
    data = pd.read_csv('../../data/processed/diabetes_processed.csv')

    # Split the data into X and y
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    # Split the data into training, validation and testing sets
    x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

    y_train = y_train.reshape(-1, 1)
    y_val = y_val.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)


    # Initialize MLP Regressor
    mlp_reg_bce = MLPClassifierMultiLabel(layers=[x_train.shape[1], 1], 
                            activation='sigmoid', 
                            optimizer='sgd', 
                            learning_rate=0.01, 
                            epochs=100, 
                            batch_size=32, 
                            early_stopping=True, 
                            random_state=42, 
                            print_cost_interval=10, 
                            wandb_log=False)
    
    mlp_reg_mse = MLPRegression(layers=[x_train.shape[1],1],
                            activation='sigmoid',
                            optimizer='sgd',
                            learning_rate=0.01,
                            epochs=100,
                            batch_size=32,
                            early_stopping=True,
                            random_state=42,
                            print_cost_interval=10,
                            wandb_log=False)
    
    costs_bce = mlp_reg_bce.fit(x_train, y_train, x_val, y_val)
    costs_mse = mlp_reg_mse.fit(x_train, y_train, x_val, y_val)

    print(costs_bce)
    print(costs_mse)

    # Plot the costs in a single figure but 2 subplots
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(costs_bce, label='BCE Loss')
    plt.title('BCE Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(costs_mse, label='MSE Loss')
    plt.title('MSE Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

def analyse_mse_wrt_columns():

    """Drop each column and try to predict MSE to see which column contributes how much to MSE"""
    data = pd.read_csv('../../data/processed/housing_data_processed.csv')

    for column in data.columns:
        data_copy = data.copy()
        y = data_copy[column]
        X = data_copy.drop(columns=[column])

        X = X.values
        y = y.values

        # Split the data into training, validation and testing sets
        x_train, x_val, x_test, y_train, y_val, y_test = split_to_train_val_test(X, y)

        # Run MLPRegressor
        mlp = MLPRegression(layers=[13, 16,32,16, 1], 
                               activation='sigmoid', 
                               optimizer='sgd', 
                               learning_rate=0.01, 
                               epochs=100, 
                               batch_size=32, 
                               early_stopping=True, 
                               random_state=42, 
                               print_cost_interval=None, 
                               wandb_log=False)
        
        costs = mlp.fit(x_train, y_train, x_val, y_val)
        predictions = mlp.predict(x_test)
        print(predictions)

        mse_score = mse(y_test, predictions)
        
        print(f'Column: {column}, MSE: {mse_score}')
