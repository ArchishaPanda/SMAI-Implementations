import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import glob
from PIL import Image, ImageDraw

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.linear_regression import linear_regression
from performance_measures import metrics_lin_reg

def load_data(path_to_train_csv, path_to_val_csv, path_to_test_csv):
    "Function To Load Data From CSV files"
    train_df = pd.read_csv(path_to_train_csv)
    test_df = pd.read_csv(path_to_test_csv)
    val_df = pd.read_csv(path_to_val_csv)

    X_train = train_df['x'].to_numpy().reshape(-1,1)
    y_train = train_df['y'].to_numpy()

    X_test = test_df['x'].to_numpy().reshape(-1,1)
    y_true = test_df['y'].to_numpy()

    X_val = val_df['x'].to_numpy().reshape(-1,1)
    y_val = val_df['y'].to_numpy()

    return [X_train,y_train,X_test,y_true,X_val,y_val]


def visualise_splits(data_splits,output_path):
    "Function To Visualise Train, Test and Val Splits"
    plt.figure(figsize=(10,6))
    plt.scatter(data_splits[0],data_splits[1],color='blue',label="Training Data",alpha=0.5)
    plt.scatter(data_splits[2],data_splits[3],color='red',label="Testing Data",alpha=0.6)
    plt.scatter(data_splits[4],data_splits[5],color='green',label="Validation Data")

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Data Splits: Training, Test, and Validation')
    plt.legend()
    plt.savefig(output_path) 

def write_metrics_to_file_lin_reg(file, metrics, learning_rate): 
    "Function To Write To Linear Regression File"       
    file.write(f"{learning_rate},{metrics[0]},{metrics[1]},{metrics[2]}")
    file.write("\n")

def write_metrics_to_file_poly_reg(file, metrics, learning_rate, degree):  
    "Function To Write To Polynomial Regression File"       
    file.write(f"{degree},{learning_rate},{metrics[0]},{metrics[1]},{metrics[2]}")
    file.write("\n")

def run_linear_regression(data_splits, learning_rate):  
    "Function That Runs Linear Regression and Reports Metrics for Train, validation and test sets"
    X_train, y_train, X_test, y_true, X_val, y_val = data_splits
    filepath = "lin_reg_train_test_metrics.txt"    

    # Model on train set
    lin_reg_object_1 = linear_regression.LinearRegression(learning_rate=learning_rate)
    lin_reg_object_1.fit(X_train,y_train)
    lin_reg_object_1.plot_results("figures/lin_reg/lin_reg_result.png")

    # Calculate metrics for train set
    y_pred_train = lin_reg_object_1.predict(X_train)
    evaluate_model_train = metrics_lin_reg.MetricsLinReg(y_train,y_pred_train)
    MSE = evaluate_model_train.MSE()
    standard_dev = evaluate_model_train.standard_deviation()
    var = evaluate_model_train.variance()

    metrics_train = [MSE,standard_dev,var]

    print("For Train Set")
    print(f"MSE:{MSE}")
    print(f"Standard Deviation:{standard_dev}")
    print(f"Variance:{var}")

    # Model on test set
    y_pred_test = lin_reg_object_1.predict(X_test)

    evaluate_model_test = metrics_lin_reg.MetricsLinReg(y_true,y_pred_test)
    MSE_test = evaluate_model_test.MSE()
    standard_dev_test = evaluate_model_test.standard_deviation()
    var_test = evaluate_model_test.variance()

    metrics_test = [MSE_test,standard_dev_test,var_test]

    print("For Test Set")
    print(f"MSE:{MSE_test}")
    print(f"Standard Deviation:{standard_dev_test}")
    print(f"Variance:{var_test}")

    # Model on val set
    y_pred_val = lin_reg_object_1.predict(X_val)

    evaluate_model_val = metrics_lin_reg.MetricsLinReg(y_val,y_pred_val)
    MSE_val = evaluate_model_val.MSE()
    standard_dev_val = evaluate_model_val.standard_deviation()
    var_val = evaluate_model_val.variance()

    metrics_val = [MSE_val,standard_dev_val,var_val]

    print("For Val Set")
    print(f"MSE:{MSE_val}")
    print(f"Standard Deviation:{standard_dev_val}")
    print(f"Variance:{var_val}")
    # Learning rate,mse,std_dev,var for train,test,val
    with open(filepath,'a+') as file:
        write_metrics_to_file_lin_reg(file,metrics_train,lin_reg_object_1.learning_rate)
        write_metrics_to_file_lin_reg(file,metrics_test,lin_reg_object_1.learning_rate)
        write_metrics_to_file_lin_reg(file,metrics_val,lin_reg_object_1.learning_rate)
    
    return MSE, MSE_test, MSE_val

def experiment_with_learning_rates(data_splits, learning_rates):
    "Function That Runs Linear Regression For Various Learning Rates"
    lowest_MSE = 1
    best_learning_rate = None

    for learning_rate in learning_rates:
        MSE, MSE_test, MSE_val = run_linear_regression(data_splits,learning_rate)
        if MSE_val < lowest_MSE:
            lowest_MSE = MSE_val
            best_learning_rate = learning_rate

    print(f"Model performs best with learning rate {best_learning_rate}")
    return best_learning_rate

def run_polynomial_regression(data_splits, k, learning_rate):
    "Function That Runs Linear Regression and Reports Metrics for Train, validation and test sets"
    X_train, y_train, X_test, y_true, X_val, y_val = data_splits
    filepath = "poly_reg_train_test_metrics.txt"    

    # Train the model
    poly_reg_object = linear_regression.PolynomialRegression(degree=k, learning_rate=learning_rate)
    poly_reg_object.fit(X_train,y_train)

    # Calculate metrics for train set
    y_pred_train = poly_reg_object.predict(X_train)
    evaluate_model_train = metrics_lin_reg.MetricsLinReg(y_train,y_pred_train)
    MSE_train = evaluate_model_train.MSE()
    standard_dev_train = evaluate_model_train.standard_deviation()
    var_train = evaluate_model_train.variance()

    metrics_train = [MSE_train,standard_dev_train, var_train]

    # Model on test set
    y_pred_test = poly_reg_object.predict(X_test)    
    evaluate_model_test = metrics_lin_reg.MetricsLinReg(y_true,y_pred_test)
    MSE_test = evaluate_model_test.MSE()
    standard_dev_test = evaluate_model_test.standard_deviation()
    var_test = evaluate_model_test.variance()

    metrics_test = [MSE_test, standard_dev_test, var_test]

    # Model on val set
    y_pred_val = poly_reg_object.predict(X_val)    
    evaluate_model_val = metrics_lin_reg.MetricsLinReg(y_val,y_pred_val)
    MSE_val = evaluate_model_val.MSE()
    standard_dev_val = evaluate_model_val.standard_deviation()
    var_val = evaluate_model_val.variance()

    metrics_val = [MSE_val, standard_dev_val, var_val]

    with open(filepath, "a+") as file:
        write_metrics_to_file_poly_reg(file,metrics_train,poly_reg_object.learning_rate,poly_reg_object.degree)
        write_metrics_to_file_poly_reg(file,metrics_test,poly_reg_object.learning_rate,poly_reg_object.degree)
        write_metrics_to_file_poly_reg(file,metrics_val,poly_reg_object.learning_rate,poly_reg_object.degree)
    
    return MSE_train, MSE_test, MSE_val


def compare_poly_reg_k_learning_rate(k_max, data_splits, learning_rates):
    "Function That Runs Polynomial Regression For Various k and learning rates"
    lowest_MSE = float('inf')
    best_k = None
    best_learning_rate = None

    for k in np.arange(1,k_max+1):
        for learning_rate in learning_rates:
            MSE_train, MSE_test, MSE_val = run_polynomial_regression(data_splits,k,learning_rate)

            if MSE_test < lowest_MSE:
                lowest_MSE = MSE_test
                best_k = k
                best_learning_rate = learning_rate
    print(f"Best k is {best_k} and best learning rate is {best_learning_rate}")
    return best_k,best_learning_rate

def save_best_model_to_file(k,learning_rate, data_splits):
    "Function To Save Best Model To File"
    filepath = "poly_reg_best_model.txt" 
    poly_best = linear_regression.PolynomialRegression(learning_rate=learning_rate,degree=k)
    X_train, y_train, X_test, y_true, X_val, y_val = data_splits

    poly_best.fit(X_train,y_train)
    
    with open(filepath, "+a") as file:
        file.write(f"k: {k}\n")
        file.write(f"Learning Rate: {learning_rate}\n")
        file.write(f"Coefficients: {poly_best.coefficients}\n")

def load_best_model_from_file(filepath="poly_reg_best_model.txt"):
    """Function to Load Best Model Details from File"""
    # From ChatGPT
    best_model_details = {}
    
    with open(filepath, 'r') as file:
        lines = file.readlines()
        
        for line in lines:
            # Parse the file content
            if line.startswith("k:"):
                best_model_details['k'] = int(line.split(":")[1].strip())
            elif line.startswith("Learning Rate:"):
                best_model_details['learning_rate'] = float(line.split(":")[1].strip())
            elif line.startswith("Coefficients:"):
                coeff_str = line.split(":")[1].strip().strip("[]")
                # Convert the coefficients from string to a list of floats
                coefficients = list(map(float, coeff_str.split(',')))
                best_model_details['coefficients'] = coefficients
    
    return best_model_details

def make_gif(image_folder,output_gif_path):
    "Function That Makes gif out of Images stored in image folder(necessarily in png format)"
    duration_per_frame = 100
    image_paths = glob.glob(f"{image_folder}*.png")
    image_paths.sort()
    frames = []   

    for image_path in image_paths:
        img = Image.open(image_path)
        img = img.resize((int(img.width * 0.5), int(img.height * 0.5)))
        draw = ImageDraw.Draw(img)
        frames.append(img)
    frames[0].save(output_gif_path,
               save_all=True,
               append_images=frames[1:],
               duration=duration_per_frame,
               loop=0,
               optimize=True)

# Load the data
data_splits = load_data("../../data/interim/lin_reg/lin_reg_train.csv","../../data/interim/lin_reg/lin_reg_val.csv","../../data/interim/lin_reg/lin_reg_test.csv")
