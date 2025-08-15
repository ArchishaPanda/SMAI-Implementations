import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from performance_measures import metrics_lin_reg

class LinearRegression:
    def __init__(self, learning_rate=0.01, gif = False):
        self.learning_rate = learning_rate
        self.coefficients = np.zeros(1) 
        self.intercept = 0
        self.max_iterations = 1000
        self.tolerance = 1e-6
        self.gif = gif
    
    def save_iteration_fig(self ,X_train, y_train, X_test, y_pred, MSE_history, std_dev_history, var_history, output_path):
        fig, axs = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle("Linear Regression Convergence")

        # Plot Training Data
        axs[0, 0].scatter(X_train, y_train, color='blue', label='Training Data')
        axs[0, 0].plot(X_test, y_pred, label="Train", color='red')
        axs[0, 0].set_title("Train Fit")
        axs[0, 0].set_xlabel("X")
        axs[0, 0].set_ylabel("Y")
        axs[0, 0].legend()

        # Plot Train Metrics
        # Plot MSE vs. Epochs
        axs[0, 1].plot(MSE_history, label='MSE', color='purple')
        axs[0, 1].set_title('MSE vs. Epochs')
        axs[0, 1].set_xlabel('Epochs')
        axs[0, 1].set_ylabel('MSE')
        axs[0, 1].legend()

        # Plot Standard Deviation vs. Epochs
        axs[1, 0].plot(std_dev_history, label='Standard Deviation', color='green')
        axs[1, 0].set_title('Standard Deviation vs. Epochs')
        axs[1, 0].set_xlabel('Epochs')
        axs[1, 0].set_ylabel('Standard Deviation')
        axs[1, 0].legend()

        # Plot Variance vs. Epochs
        axs[1, 1].plot(var_history, label='Variance', color='orange')
        axs[1, 1].set_title('Variance vs. Epochs')
        axs[1, 1].set_xlabel('Epochs')
        axs[1, 1].set_ylabel('Variance')
        axs[1, 1].legend()

        plt.savefig(output_path)
    
    def fit(self, X, y):
        self.X = X
        self.Y = y

        prev_weights = np.zeros_like(self.coefficients)

        MSE_history = []
        std_dev_history = []
        var_history = []

        for i in range(self.max_iterations):
            prev_weights = self.coefficients.copy()                   
            self.update_weights()    
            weight_change = np.linalg.norm(self.coefficients - prev_weights)

            if self.gif:
                y_pred = self.predict(X)

                perf_object = metrics_lin_reg.MetricsLinReg(y,y_pred)
                MSE = perf_object.MSE()
                std_dev = perf_object.standard_deviation()
                variance = perf_object.variance()

                MSE_history.append(MSE)
                std_dev_history.append(std_dev)
                var_history.append(variance)

                self.save_iteration_fig(X,y,X,y_pred,MSE_history,std_dev_history,var_history,f"../../assignments/1/figures/lin_reg/for_gif/iteration_{i + 1:04d}.png")

            if weight_change < self.tolerance:
                break    

    def update_weights(self):
        m = self.X.shape[0]
        Y_pred = self.predict(self.X)

        dW = (-2/m) * (self.X.T.dot(self.Y - Y_pred))
        db = (-2) * np.sum( self.Y - Y_pred ) / m

        self.coefficients = self.coefficients - self.learning_rate * dW       
        self.intercept = self.intercept - self.learning_rate * db 

    def predict_single(self, x):
        return np.dot(x, self.coefficients) + self.intercept
    
    def predict(self,X):
        return np.array([self.predict_single(x) for x in X])
    
    def plot_results(self,output_path):
        plt.figure(figsize=(10,6))
        plt.scatter(self.X,self.Y,color='blue',label="Training Data",alpha=0.5)

        # Generate line based on min and max of X_train
        x_min, x_max = self.X.min(), self.X.max()
        x_line = np.linspace(x_min, x_max, 100)  # 100 points for smooth line
        
        # Calculate corresponding y values
        y_line = (self.coefficients * x_line) + self.intercept
    
        # Plot the fitted line
        plt.plot(x_line, y_line, color='red', label="Fitted Line")
        plt.title(f"Linear Regression On Train: Learning Rate {self.learning_rate}")
        plt.legend()
        plt.savefig(output_path)

class PolynomialRegression:
    def __init__(self, learning_rate = 0.01, degree = 1, regularization = None, lambda_= 0.01, gif = False, max_iterations = 1000):
        self.learning_rate = learning_rate
        self.degree = degree
        self.coefficients = None
        self.max_iterations = max_iterations
        self.tolerance = 1e-6
        self.regularization = regularization
        self.lambda_ = lambda_
        self.gif = gif
    
    def set_coefficients(self, coeffs):
        """Manually set the polynomial coefficients."""
        if len(coeffs) != self.degree + 1:
            raise ValueError(f"Expected {self.degree + 1} coefficients, got {len(coeffs)}.")
        self.coefficients = np.array(coeffs)

    def _transform(self, X):
        # Transform X to include polynomial features
        X_poly = np.ones((X.shape[0], 1))  # Start with a column of ones (bias term)
        for i in range(1, self.degree + 1):
            X_poly = np.hstack((X_poly, X ** i))
        return X_poly
    
    def save_iteration_fig(self,X_train, y_train, X_test, y_pred, MSE_history, std_dev_history, var_history, output_path):
        fig, axs = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Polynomial Regression Convergence - Degree {self.degree}')

        # Plot Training Data
        axs[0, 0].scatter(X_train, y_train, color='blue', label='Training Data')

        combined = list(zip(X_test, y_pred))
        combined_sorted = sorted(combined)
        x_sorted, y_sorted = zip(*combined_sorted)
        x_sorted = list(x_sorted)
        y_sorted = list(y_sorted)

        axs[0, 0].plot(x_sorted, y_sorted, label="Fitted Curve", color='red')
        axs[0, 0].set_title("Train Fit")
        axs[0, 0].set_xlabel("X")
        axs[0, 0].set_ylabel("Y")
        axs[0, 0].legend()

        # Plot Train Metrics
        # Plot MSE vs. Epochs
        axs[0, 1].plot(MSE_history, label='MSE', color='purple')
        axs[0, 1].set_title('MSE vs. Epochs')
        axs[0, 1].set_xlabel('Epochs')
        axs[0, 1].set_ylabel('MSE')
        axs[0, 1].legend()

        # Plot Standard Deviation vs. Epochs
        axs[1, 0].plot(std_dev_history, label='Standard Deviation', color='green')
        axs[1, 0].set_title('Standard Deviation vs. Epochs')
        axs[1, 0].set_xlabel('Epochs')
        axs[1, 0].set_ylabel('Standard Deviation')
        axs[1, 0].legend()

        # Plot Variance vs. Epochs
        axs[1, 1].plot(var_history, label='Variance', color='orange')
        axs[1, 1].set_title('Variance vs. Epochs')
        axs[1, 1].set_xlabel('Epochs')
        axs[1, 1].set_ylabel('Variance')
        axs[1, 1].legend()

        plt.savefig(output_path)

    def fit(self, X, y):
        X_poly = self._transform(X)
        m, n = X_poly.shape
        if self.coefficients is None:
            self.coefficients = np.zeros(n)

        MSE_history = []
        std_dev_history = []
        var_history = []

        for iteration in range(self.max_iterations):
            y_pred = X_poly.dot(self.coefficients)

            if self.gif:
                perf_object = metrics_lin_reg.MetricsLinReg(y,y_pred)
                MSE = perf_object.MSE()
                std_dev = perf_object.standard_deviation()
                variance = perf_object.variance()

                MSE_history.append(MSE)
                std_dev_history.append(std_dev)
                var_history.append(variance)

                self.save_iteration_fig(X,y,X,y_pred,MSE_history,std_dev_history,var_history,f"../../assignments/1/figures/lin_reg/for_gif/{self.degree}/iteration_{iteration + 1:04d}.png")

            # Compute gradients
            gradient = -(2/m) * X_poly.T.dot(y - y_pred)

            if self.regularization == 'L2':
                gradient += 2 * self.lambda_ * self.coefficients  
                gradient[0] -= 2 * self.lambda_ * self.coefficients[0]  
            
            elif self.regularization == 'L1':
                gradient += self.lambda_ * np.sign(self.coefficients)
                gradient[0] -= self.lambda_ * np.sign(self.coefficients[0])  

            # Update coefficients
            prev_coefficients = self.coefficients.copy()
            self.coefficients -= self.learning_rate * gradient

            # Check for convergence
            weight_change = np.linalg.norm(self.coefficients - prev_coefficients)
            if weight_change < self.tolerance:
                break
    
    def predict(self, X):
        X_poly = self._transform(X)
        return X_poly.dot(self.coefficients)

    def plot_results(self, X_train, y_train, output_path):
        plt.figure(figsize=(10, 6))
        plt.scatter(X_train, y_train, color='blue', label="Training Data", alpha=0.5)

        # Generate line based on min and max of X_train
        x_min, x_max = X_train.min(), X_train.max()
        x_line = np.linspace(x_min, x_max, 100)   

        x_line_reshaped = x_line.reshape(-1, 1)

        # Calculate corresponding y values
        X_poly_line = self._transform(x_line_reshaped)
        y_line = X_poly_line.dot(self.coefficients)


        # Plot the fitted polynomial curve
        plt.plot(x_line, y_line, color='red', label="Fitted Polynomial Curve")
        plt.title(f"Polynomial Regression On Train: Degree {self.degree}, Learning Rate {self.learning_rate}")
        plt.legend()
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.savefig(output_path)