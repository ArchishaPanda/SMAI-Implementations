import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.linear_regression import linear_regression
from performance_measures import metrics_lin_reg

path_to_csv = "../../data/external/regularisation.csv"
output_path = "figures/lin_reg/data_vis/regularisation_data_split.png"

def load_data(path_to_train_csv, path_to_val_csv, path_to_test_csv):
    "Function To Load Data From CSV"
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
    "Function To Visualise Train Test Val Split in Data"
    plt.figure(figsize=(10,6))
    plt.scatter(data_splits[0],data_splits[1],color='blue',label="Training Data",alpha=0.5)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Regularisation Training Set')
    plt.legend()
    plt.savefig(output_path)
    
def fit_higher_degree_polynomial(data_split_reg):
    "Experiment Fitting Different Degree Curves To Data and Finding Best Fit"
    X_train, y_train, X_test, y_true, X_val, y_val = data_split_reg

    mse_s_test = []
    mse_s_train = []

    file_path = f"overfit_metrics.txt"
    degree_plots = []  # Store data for plotting

    with open(file_path, "+a") as file:
        for degree in range(1, 21):
            poly_reg_obj = linear_regression.PolynomialRegression(degree=degree)
            poly_reg_obj.fit(X_train, y_train)

            y_pred_train = poly_reg_obj.predict(X_train)
            evaluate_model = metrics_lin_reg.MetricsLinReg(y_train,y_pred_train)
            MSE = evaluate_model.MSE()
            std_dev = evaluate_model.standard_deviation()
            var = evaluate_model.variance()
            mse_s_train.append(MSE)

            file.write(f"Degree: {degree}\n")
            file.write(f"For train dataset\n")
            file.write(f"MSE: {MSE}\n")
            file.write(f"Standard Deviation: {std_dev}\n")
            file.write(f"Variance: {var}\n")
            file.write("\n")

            y_pred_test = poly_reg_obj.predict(X_test)
            evaluate_model_test = metrics_lin_reg.MetricsLinReg(y_true,y_pred_test)
            MSE_test= evaluate_model_test.MSE()
            std_dev_test = evaluate_model_test.standard_deviation()
            var_test = evaluate_model_test.variance()
            mse_s_test.append(MSE_test)

            file.write(f"For test dataset\n")
            file.write(f"MSE: {MSE_test}\n")
            file.write(f"Standard Deviation: {std_dev_test}\n")
            file.write(f"Variance: {var_test}\n")
            file.write("\n")

            # Store data for plotting
            degree_plots.append((degree, X_train, y_train, X_train, y_pred_train, MSE, std_dev, var))

    # Plot error vs complexity plot
    degrees = np.arange(1,21)
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, mse_s_train, marker='o', label='Training Error', color='blue')
    plt.plot(degrees, mse_s_test, marker='o', label='Test Error', color='red')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Mean Square Error vs Polynomial Degree')
    plt.legend()
    plt.ylim(0,0.03)
    plt.xlim(1,20)

    plt.savefig("figures/lin_reg/regularisation/without_reg/overfit_demo.png")

    plot_all_with_metrics(degree_plots, f"figures/lin_reg/regularisation/without_reg/all_degrees_plot.png")

    
def fit_higher_degree_polynomial_with_reg(data_split_reg, regularization_type):
    "Plot With Regularisation"
    X_train, y_train, X_test, y_true, X_val, y_val = data_split_reg

    mse_s_test = []
    mse_s_train = []

    file_path = f"overfit_metrics_reg{regularization_type}.txt"
    degree_plots = []

    with open(file_path, "+a") as file:
        for degree in range(1, 21):
            poly_reg_obj = linear_regression.PolynomialRegression(degree=degree, regularization=regularization_type)
            poly_reg_obj.fit(X_train, y_train)

            y_pred = poly_reg_obj.predict(X_train)

            evaluate_model = metrics_lin_reg.MetricsLinReg(y_train, y_pred)
            MSE = evaluate_model.MSE()
            std_dev = evaluate_model.standard_deviation()
            var = evaluate_model.variance()

            mse_s_train.append(MSE)

            file.write(f"Degree: {degree}\n")
            file.write(f"For train dataset\n")
            file.write(f"MSE: {MSE}\n")
            file.write(f"Standard Deviation: {std_dev}\n")
            file.write(f"Variance: {var}\n")
            file.write("\n")

            y_pred_test = poly_reg_obj.predict(X_test)

            evaluate_model_test = metrics_lin_reg.MetricsLinReg(y_true, y_pred_test)
            MSE_test = evaluate_model_test.MSE()
            std_dev_test = evaluate_model_test.standard_deviation()
            var_test = evaluate_model_test.variance()
            mse_s_test.append(MSE_test)

            file.write(f"For test dataset\n")
            file.write(f"MSE: {MSE_test}\n")
            file.write(f"Standard Deviation: {std_dev_test}\n")
            file.write(f"Variance: {var_test}\n")
            file.write("\n")

            degree_plots.append((degree, X_train, y_train, X_train, y_pred, MSE, std_dev, var))

    # Plot error vs complexity plot
    degrees = np.arange(1, 21)
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, mse_s_train, marker='o', label='Training Error', color='blue')
    plt.plot(degrees, mse_s_test, marker='o', label='Test Error', color='red')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Mean Square Error vs Polynomial Degree')
    plt.legend()

    plt.ylim(0,0.03)
    plt.xlim(1,20)
    plt.savefig(f"figures/lin_reg/regularisation/{regularization_type}_reg/overfit_demo.png")
    plot_all_with_metrics(degree_plots, f"figures/lin_reg/regularisation/{regularization_type}_reg/all_degrees_plot.png")


def plot_all_with_metrics(degree_plots, output_path):
    "PLotting Function To Show Polynomial Regression"
    fig, axs = plt.subplots(5, 4, figsize=(20, 20))
    fig.suptitle('Polynomial Regression Fits for Different Degrees')

    for idx, (degree, X_train, y_train, X_train_pred, y_pred, MSE, std_dev, var) in enumerate(degree_plots):
        row, col = divmod(idx, 4)
        ax = axs[row, col]

        ax.scatter(X_train, y_train, color='blue', label='Training Data', alpha=0.5)

        combined = list(zip(X_train_pred, y_pred))
        combined_sorted = sorted(combined)
        x_sorted, y_sorted = zip(*combined_sorted)

        ax.plot(x_sorted, y_sorted, color='red', label=f"Fitted Curve (Degree {degree})")
        ax.set_title(f"Degree {degree}")
        ax.text(0.3, 0.95, f'MSE: {MSE:.4f}\nStd Dev: {std_dev:.4f}\nVar: {var:.4f}', 
                transform=ax.transAxes, fontsize=10, ha='center', va='top')

        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path)

train_path = "../../data/interim/regularization/regularize_train.csv"
test_path = "../../data/interim/regularization/regularize_test.csv"
val_path = "../../data/interim/regularization/regularize_val.csv"

data_splits = load_data(train_path,test_path,val_path)
visualise_splits(data_splits,"figures/lin_reg/data_vis/regularisation_data_split.png")

fit_higher_degree_polynomial(data_splits)
fit_higher_degree_polynomial_with_reg(data_splits,"L2")
fit_higher_degree_polynomial_with_reg(data_splits,"L1")
