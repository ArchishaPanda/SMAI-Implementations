import numpy as np
import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from performance_measures.metrics import Metrics

import wandb
from sklearn.metrics import r2_score

def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z_clipped))

def tanh(z):
    return np.tanh(z)

def relu(z):
    return np.maximum(0, z)

def linear(z):
    return z

def softmax(z):
    exps = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exps / np.sum(exps, axis=1, keepdims=True)

def sigmoid_derivative(z):
    return sigmoid(z) * (1 - sigmoid(z))


def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2

def relu_derivative(z):
    return np.where(z > 0, 1, 0)

def linear_derivative(z):
    return np.ones_like(z)

def log_likelihood_loss(a, y):
    return -np.dot(y, softmax(a).T)   
    
def cross_entropy_loss(y_true, y_pred):
    epsilon = 1e-15  # To prevent log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

def binary_loss(y_true, y_pred):
    epsilon = 1e-15  # To prevent log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / y_true.shape[0]

def hamming_loss(y_true, y_pred):
    return np.mean(y_true != y_pred)

# MLP class
class MLPClassifier():
    def __init__(self, layers, learning_rate=0.1, epochs=1000, batch_size=32, activation='softmax', optimizer='sgd', early_stopping=False, random_state = None, wandb_log = False, print_cost_interval = None):
        assert activation.lower() in ['sigmoid', 'tanh', 'relu', 'linear', 'softmax'], "Invalid activation function"
        assert optimizer.lower() in ['sgd', 'batch_gd', 'mini_batch_gd'], "Invalid optimizer"

        if random_state:     
            np.random.seed(random_state)

        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.optimizer = optimizer
        self.early_stopping = early_stopping
        self.weights = self._init_weights()
        self.biases = self._init_biases()
        self.wandb_log = wandb_log  # Log hyperparameters to wandb
        self.print_cost_interval = print_cost_interval

        # For early stopping
        self.early_stopping = early_stopping
        self.patience = 10
        self.patience_counter = 0
        self.best_cost = np.inf

        self.activation_functions = {
            'sigmoid': (sigmoid, sigmoid_derivative),
            'tanh': (tanh, tanh_derivative),
            'relu': (relu, relu_derivative),
            'linear': (linear, linear_derivative),
        }

    def _init_weights(self):
        weights = []
        for i in range(len(self.layers) - 1):
            weights.append(np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2/self.layers[i] + self.layers[i+1]))
        return weights

    def _init_biases(self):
        biases = []
        for i in range(len(self.layers) - 1):
            biases.append(np.zeros((1, self.layers[i+1])))
        return biases
    
    def forward_propagation(self,X):
        activations = [X]
        zs = []

        # Hidden layers can use any activation function
        for i in range(len(self.weights)-1):
            W = self.weights[i]
            b = self.biases[i]
            z = np.dot(activations[-1],W) + b
            zs.append(z)
            A = self.activation_functions[self.activation][0](z)
            activations.append(A)

        # Output layer uses softmax activation function if multiclass otherwise sigmoid
        W = self.weights[-1]
        b = self.biases[-1]
        z = np.dot(activations[-1],W) + b
        zs.append(z)
        A = softmax(z)       
        activations.append(A)

        return activations, zs

    def backpropagation(self, activations, zs, y):
        dW = [np.zeros(w.shape) for w in self.weights]
        db = [np.zeros(b.shape) for b in self.biases]

        delta = (activations[-1] - y)
        db[-1] = np.sum(delta, axis=0, keepdims=True) 
        dW[-1] = np.dot(activations[-2].T,delta)

        for i in range(len(self.weights)-2, -1, -1):
            delta = np.dot(delta, self.weights[i+1].T) * self.activation_functions[self.activation][1](zs[i])
            activations[i] = activations[i].reshape(-1,self.layers[i])
            dW[i] = np.dot(activations[i].T, delta)
            db[i] = np.sum(delta, axis=0, keepdims=True)

        return dW,db
    
    def update_parameters(self, dW, db):
        for i in range(len(self.weights)):      
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        costs = []
        for epoch in range(self.epochs):
            if self.optimizer == 'sgd':
                self._sgd(X_train, y_train)
            elif self.optimizer == 'batch_gd':
                self._batch_gd(X_train, y_train)
            elif self.optimizer == 'mini_batch_gd':
                self._mini_batch_gd(X_train, y_train)

            # Train accuracy
            # metrics_obj = Metrics(np.argmax(y_train,axis=1)+3, self.predict(X_train)+3)
            # train_acc = metrics_obj.accuracy()

            # Val accuracy
            # metrics = Metrics(np.argmax(y_val,axis=1)+3, self.predict(X_val)+3)
            # val_acc = metrics.accuracy()

            if X_val is not None and y_val is not None:
                val_cost = self._cost(X_val, y_val)

            # If early stopping is enabled, check the validation cost
            if self.early_stopping and X_val is not None and y_val is not None:
                # Check if validation cost has improved
                if val_cost < self.best_cost:
                    self.best_cost = val_cost
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # If patience is exhausted, stop training
                if self.patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch}')
                    break

            cost = self._cost(X_train, y_train)
            costs.append(cost)

            if self.print_cost_interval and epoch % self.print_cost_interval == 0:
                print(f"Cost at epoch {epoch}: {cost}")

            if self.wandb_log:
                data_to_wandb = {
                    "epoch": epoch+1,
                    "train_loss": cost,
                    "val_loss": val_cost,
                    # "train_acc": train_acc,
                    # "val_acc": val_acc
                }

                wandb.log(data_to_wandb) 
        return costs       
    
    def _sgd(self, X_train, y_train):
        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)
            self.update_parameters(dW, db)

    def _batch_gd(self, X_train, y_train):
        dW_final = [np.zeros(w.shape) for w in self.weights]
        db_final = [np.zeros(b.shape) for b in self.biases]

        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)

            for j in range(len(self.weights)):
                dW_final[j] += dW[j]
                db_final[j] += db[j]
        # Update taking the average of the gradients
        dW_final = [dW / X_train.shape[0] for dW in dW_final]
        db_final = [db / X_train.shape[0] for db in db_final]
        self.update_parameters(dW_final, db_final)

    def _mini_batch_gd(self, X_train, y_train):
        num_batches = X_train.shape[0] // self.batch_size
        for i in range(num_batches):
            dW_batch = [np.zeros(w.shape) for w in self.weights]
            db_batch = [np.zeros(b.shape) for b in self.biases]
            X_batch = X_train[i*self.batch_size:(i+1)*self.batch_size]
            y_batch = y_train[i*self.batch_size:(i+1)*self.batch_size]

            for j in range(X_batch.shape[0]):
                X_sample = X_batch[j]
                y_sample = y_batch[j]
                activations, zs = self.forward_propagation(X_sample)
                dW, db = self.backpropagation(activations, zs, y_sample)

                for k in range(len(self.weights)):
                    dW_batch[k] += dW[k]
                    db_batch[k] += db[k]
            # Update taking the average of the gradients    
            dW_batch = [dW / X_batch.shape[0] for dW in dW_batch]
            db_batch = [db / X_batch.shape[0] for db in db_batch]

            self.update_parameters(dW_batch, db_batch)          

    def gradient_checking(self,X_sample,y_sample, epsilon=1e-7):
        # Perform forward propagation to compute activations and zs
        activations, zs = self.forward_propagation(X_sample)

        # Compute analytical gradients using backpropagation
        dW_analytical, db_analytical = self.backpropagation(activations, zs, y_sample)

        # Numerical gradient checking
        dW_numerical = [np.zeros_like(w) for w in self.weights]
        db_numerical = [np.zeros_like(b) for b in self.biases]

        # Check gradients for weights
        for l in range(len(self.weights)):
            grad = np.zeros_like(self.weights[l])
            for i in range(self.weights[l].shape[0]):
                for j in range(self.weights[l].shape[1]):
                    self.weights[l][i][j] += epsilon
                    cost_plus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] -= 2 * epsilon
                    cost_minus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] += epsilon
                    grad[i][j] = (cost_plus - cost_minus) / (2 * epsilon)
            dW_numerical[l] = grad

        # Check gradients for biases
        for l in range(len(self.biases)):
            grad = np.zeros_like(self.biases[l])
            for i in range(self.biases[l].shape[0]):
                self.biases[l][i] += epsilon
                cost_plus = self._cost(X_sample, y_sample)
                self.biases[l][i] -= 2 * epsilon
                cost_minus = self._cost(X_sample, y_sample)
                self.biases[l][i] += epsilon
                grad[i] = (cost_plus - cost_minus) / (2 * epsilon)
            db_numerical[l] = grad

        # Compare analytical and numerical gradients
        for l in range(len(self.weights)):
            print(f"Layer {l+1}")
            weight_diff = np.linalg.norm(dW_analytical[l] - dW_numerical[l])/np.linalg.norm(dW_analytical[l]+dW_numerical[l])
            bias_diff = np.linalg.norm(db_analytical[l] - db_numerical[l])/np.linalg.norm(db_analytical[l]+db_numerical[l])

            print(f"Weight difference: {weight_diff}")
            print(f"Bias difference: {bias_diff}")

    def predict(self, X_test):
        activations, _ = self.forward_propagation(X_test)
        return np.argmax(activations[-1],axis = 1)
    
    def _cost(self, X, y):
        activations,_ = self.forward_propagation(X)
        return cross_entropy_loss(y,activations[-1])

class MLPClassifierMultiLabel():
    """Class specifically dwsigned for handling multi-label classification"""
    def __init__(self, layers, learning_rate=0.1, epochs=1000, batch_size=32, activation='relu', optimizer='sgd', early_stopping=False, random_state = None, wandb_log = False, print_cost_interval = None):
        assert activation.lower() in ['sigmoid', 'tanh', 'relu', 'linear', 'softmax'], "Invalid activation function"
        assert optimizer.lower() in ['sgd', 'batch_gd', 'mini_batch_gd'], "Invalid optimizer"

        if random_state:     
            np.random.seed(random_state)

        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.optimizer = optimizer
        self.early_stopping = early_stopping
        self.weights = self._init_weights()
        self.biases = self._init_biases()
        self.wandb_log = wandb_log  # Log hyperparameters to wandb
        self.print_cost_interval = print_cost_interval

        # For early stopping
        self.early_stopping = early_stopping
        self.patience = 20
        self.patience_counter = 0
        self.best_cost = np.inf

        self.activation_functions = {
            'sigmoid': (sigmoid, sigmoid_derivative),
            'tanh': (tanh, tanh_derivative),
            'relu': (relu, relu_derivative),
            'linear': (linear, linear_derivative),
        }

    def _init_weights(self):
        # return [np.random.randn(self.layers[i], self.layers[i+1]) for i in range(len(self.layers) - 1)]
        return [np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2 / self.layers[i])
            for i in range(len(self.layers) - 1)]

    def _init_biases(self):
        return [np.zeros((1, self.layers[i+1])) for i in range(len(self.layers) - 1)]
    
    def forward_propagation(self,X):
        A = X
        activations = [X]
        zs = []

        # Hidden layers can use any activation function
        for i in range(len(self.weights)-1):
            W = self.weights[i]
            b = self.biases[i]
            z = np.dot(activations[-1],W) + b
            zs.append(z)
            A = self.activation_functions[self.activation][0](z)
            activations.append(A)

        # Output layer uses softmax activation function if multiclass otherwise sigmoid
        W = self.weights[-1]
        b = self.biases[-1]
        z = np.dot(activations[-1],W) + b
        zs.append(z)
        A = sigmoid(z)
        activations.append(A)

        return activations, zs
    
    def backpropagation(self, activations, zs, y):
        dW = [np.zeros(w.shape) for w in self.weights]
        db = [np.zeros(b.shape) for b in self.biases]

        delta = (activations[-1] - y) * self.activation_functions['sigmoid'][1](zs[-1])
        db[-1] = np.sum(delta, axis=0, keepdims=True)
        dW[-1] = np.dot(activations[-2].T,delta)

        for i in range(len(self.weights)-2, -1, -1):
            delta = np.dot(delta, self.weights[i+1].T) * self.activation_functions[self.activation][1](zs[i])
            activations[i] = activations[i].reshape(-1,self.layers[i])
            dW[i] = np.dot(activations[i].T, delta)
            db[i] = np.sum(delta, axis=0, keepdims=True)

        return dW,db   

    
    def update_parameters(self, dW, db):
        for i in range(len(self.weights)): 
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        costs = []
        for epoch in range(self.epochs):
            if self.optimizer == 'sgd':
                self._sgd(X_train, y_train)
            elif self.optimizer == 'batch_gd':
                self._batch_gd(X_train, y_train)
            elif self.optimizer == 'mini_batch_gd':
                self._mini_batch_gd(X_train, y_train)

            # Compute cost after every epoch
            cost_train = self._cost(X_train, y_train)
            costs.append(cost_train)

            train_acc = 1 - hamming_loss(y_train, self.predict(X_train))

            # Compute validation loss and accuracy
            if X_val is not None and y_val is not None:
                val_loss = self._cost(X_val, y_val)
                val_acc = 1 - hamming_loss(y_val, self.predict(X_val))

            # Log train loss to wandb
            data_to_wandb = {
                "epoch": epoch+1,
                "train_loss": cost_train,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc
            }

            # If early stopping is enabled, check the validation cost
            if self.early_stopping and X_val is not None and y_val is not None:

                # Check if validation cost has improved
                if val_loss < self.best_cost:
                    self.best_cost = val_loss
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # If patience is exhausted, stop training
                if self.patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch}')
                    break            
            
            if self.wandb_log:
                wandb.log(data_to_wandb)
            
            if self.print_cost_interval and epoch % self.print_cost_interval == 0:
                print(f"Cost at epoch {epoch}: {cost_train}")

        return costs
    
    def _sgd(self, X_train, y_train):
        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)
            self.update_parameters(dW, db)

    def _batch_gd(self, X_train, y_train):
        dW_final = [np.zeros(w.shape) for w in self.weights]
        db_final = [np.zeros(b.shape) for b in self.biases]

        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)

            for j in range(len(self.weights)):
                dW_final[j] += dW[j]
                db_final[j] += db[j]
        # Update taking the average of the gradients
        dW_final = [dW / X_train.shape[0] for dW in dW_final]
        db_final = [db / X_train.shape[0] for db in db_final]
        self.update_parameters(dW_final, db_final)

    def _mini_batch_gd(self, X_train, y_train):
        num_batches = X_train.shape[0] // self.batch_size
        for i in range(num_batches):
            dW_batch = [np.zeros(w.shape) for w in self.weights]
            db_batch = [np.zeros(b.shape) for b in self.biases]
            X_batch = X_train[i*self.batch_size:(i+1)*self.batch_size]
            y_batch = y_train[i*self.batch_size:(i+1)*self.batch_size]

            for j in range(X_batch.shape[0]):
                X_sample = X_batch[j]
                y_sample = y_batch[j]
                activations, zs = self.forward_propagation(X_sample)
                dW, db = self.backpropagation(activations, zs, y_sample)

                for k in range(len(self.weights)):
                    dW_batch[k] += dW[k]
                    db_batch[k] += db[k]
            # Update taking the average of the gradients    
            dW_batch = [dW / X_batch.shape[0] for dW in dW_batch]
            db_batch = [db / X_batch.shape[0] for db in db_batch]

            self.update_parameters(dW_batch, db_batch)
    
    def predict(self, X_test, threshold = 0.5):
        activations, _ = self.forward_propagation(X_test)
        return (activations[-1] > threshold).astype(int)
    
    def _cost(self, X, y):
        activations, _ = self.forward_propagation(X)
        return binary_loss(y, activations[-1])

class MLPRegression():
    def __init__(self, layers, activation='relu', learning_rate=0.01, optimizer='sgd', epochs=100, early_stopping=False, batch_size = 32, wandb_log = False, print_cost_interval = None, random_state = None):
        if random_state:     
            np.random.seed(random_state)
        
        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.optimizer = optimizer
        self.early_stopping = early_stopping
        self.weights = self._init_weights()
        self.biases = self._init_biases()
        self.loss_history = []

        self.wandb_log = wandb_log
        self.print_cost_interval = print_cost_interval

        # For early stopping
        self.early_stopping = early_stopping
        self.patience = 10
        self.patience_counter = 0
        self.best_cost = np.inf

        self.activation_functions = {
            'sigmoid': (sigmoid, sigmoid_derivative),
            'tanh': (tanh, tanh_derivative),
            'relu': (relu, relu_derivative),
            'linear': (linear, linear_derivative),
        }
    
    def _init_weights(self):
        weights = []
        for i in range(len(self.layers) - 1):
            weights.append(np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2/self.layers[i]))
        return weights
    
    def _init_biases(self):
        return [np.zeros((1, self.layers[i+1])) for i in range(len(self.layers) - 1)]
    
    def forward_propagation(self,X):
        activations = [X]
        zs = []

        # Hidden layers can use any activation function
        for i in range(len(self.weights)-1):
            W = self.weights[i]
            b = self.biases[i]
            z = np.dot(activations[-1],W) + b
            zs.append(z)
            A = self.activation_functions[self.activation][0](z)
            activations.append(A)

        # Output layer uses softmax activation function if multiclass otherwise sigmoid
        W = self.weights[-1]
        b = self.biases[-1]
        z = np.dot(activations[-1],W) + b
        zs.append(z)
        A  = z
        activations.append(A)
        return activations, zs
    
    def backpropagation(self, activations, zs, y, X):
        dW = [np.zeros(w.shape) for w in self.weights]
        db = [np.zeros(b.shape) for b in self.biases]

        delta = (activations[-1] - y)
        db[-1] = np.sum(delta, axis=0, keepdims=True) 
        dW[-1] = np.dot(activations[-2].T,delta)

        for i in range(len(self.weights)-2, -1, -1):
            delta = np.dot(delta, self.weights[i+1].T) * self.activation_functions[self.activation][1](zs[i])
            activations[i] = activations[i].reshape(-1,self.layers[i])
            dW[i] = np.dot(activations[i].T, delta)
            db[i] = np.sum(delta, axis=0, keepdims=True)

        return dW,db

    def update_parameters(self, dW, db):
        for i in range(len(self.weights)):      
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]
    
    def fit(self,X_train, y_train, X_val,y_val):
        for epoch in range(self.epochs):
            if self.optimizer == 'sgd':
                self._sgd(X_train, y_train)
            elif self.optimizer == 'batch_gd':
                self._batch_gd(X_train, y_train)
            elif self.optimizer == 'mini_batch_gd':
                self._mini_batch_gd(X_train, y_train)
            
            # Compute cost after every epoch
            cost_train = self._cost(X_train, y_train)
            self.loss_history.append(cost_train)

            if X_val is not None and y_val is not None:
                val_cost = self._cost(X_val, y_val)

           # If early stopping is enabled, check the validation cost
            if self.early_stopping and X_val is not None and y_val is not None:
                # Check if validation cost has improved
                if val_cost < self.best_cost:
                    self.best_cost = val_cost
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # If patience is exhausted, stop training
                if self.patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch}')
                    break
            
            if self.wandb_log:
                data_to_wandb = {
                    "epoch": epoch+1,
                    "val_loss": val_cost,
                    "train_loss": cost_train
                }
                wandb.log(data_to_wandb)
            
            if self.print_cost_interval and epoch % self.print_cost_interval == 0:
                print(f"Cost at epoch {epoch}: {cost_train}")
                # print(f"Validation cost at epoch {epoch}: {val_cost}")
            
        return self.loss_history
    
    def _sgd(self, X, y):
        for i in range(X.shape[0]):
            X_sample = X[i]
            y_sample = y[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample, X)
            self.update_parameters(dW, db)

    def _batch_gd(self, X, y):
        dW_final = [np.zeros(w.shape) for w in self.weights]
        db_final = [np.zeros(b.shape) for b in self.biases]

        for i in range(X.shape[0]):
            X_sample = X[i]
            y_sample = y[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample, X)

            for j in range(len(self.weights)):
                dW_final[j] += dW[j]
                db_final[j] += db[j]
        # Update taking the average of the gradients
        dW_final = [dW / X.shape[0] for dW in dW_final]

        db_final = [db / X.shape[0] for db in db_final]
        self.update_parameters(dW_final, db_final)

    def _mini_batch_gd(self, X, y):
        num_batches = X.shape[0] // self.batch_size
        for i in range(num_batches):
            dW_batch = [np.zeros(w.shape) for w in self.weights]
            db_batch = [np.zeros(b.shape) for b in self.biases]
            X_batch = X[i*self.batch_size:(i+1)*self.batch_size]
            y_batch = y[i*self.batch_size:(i+1)*self.batch_size]

            for j in range(X_batch.shape[0]):
                X_sample = X_batch[j]
                y_sample = y_batch[j]
                activations, zs = self.forward_propagation(X_sample)
                dW, db = self.backpropagation(activations, zs, y_sample, X)

                for k in range(len(self.weights)):
                    dW_batch[k] += dW[k]
                    db_batch[k] += db[k]
            # Update taking the average of the gradients    
            dW_batch = [dW / X_batch.shape[0] for dW in dW_batch]
            db_batch = [db / X_batch.shape[0] for db in db_batch]

            self.update_parameters(dW_batch, db_batch)

    def predict(self, X_test):
        activations, _ = self.forward_propagation(X_test)
        return activations[-1]
    
    def mse(self,y_true,y_pred):
        return 0.5*np.mean((y_true - y_pred)**2)

    def rmse(self,y_true,y_pred):
        return np.sqrt(np.mean((y_true - y_pred)**2))
    
    def mae(self,y_true,y_pred):
        return np.mean(np.abs(y_true - y_pred))

    def r2(self,y_true,y_pred):
        return r2_score(y_true, y_pred)
    
    def _cost(self, X, y):
        activations= self.predict(X)
        mse = self.mse(y, activations)
        return mse
    
    def gradient_checking(self,X_sample,y_sample, epsilon=1e-7):
        # Perform forward propagation to compute activations and zs
        activations, zs = self.forward_propagation(X_sample)

        # Compute analytical gradients using backpropagation
        dW_analytical, db_analytical = self.backpropagation(activations, zs, y_sample,X_sample)

        # Numerical gradient checking
        dW_numerical = [np.zeros_like(w) for w in self.weights]
        db_numerical = [np.zeros_like(b) for b in self.biases]

        # Check gradients for weights
        for l in range(len(self.weights)):
            grad = np.zeros_like(self.weights[l])
            for i in range(self.weights[l].shape[0]):
                for j in range(self.weights[l].shape[1]):
                    self.weights[l][i][j] += epsilon
                    cost_plus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] -= 2 * epsilon
                    cost_minus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] += epsilon
                    grad[i][j] = (cost_plus - cost_minus) / (2 * epsilon)
            dW_numerical[l] = grad

        # Check gradients for biases
        for l in range(len(self.biases)):
            grad = np.zeros_like(self.biases[l])
            for i in range(self.biases[l].shape[0]):
                self.biases[l][i] += epsilon
                cost_plus = self._cost(X_sample, y_sample)
                self.biases[l][i] -= 2 * epsilon
                cost_minus = self._cost(X_sample, y_sample)
                self.biases[l][i] += epsilon
                grad[i] = (cost_plus - cost_minus) / (2 * epsilon)
            db_numerical[l] = grad

        # Compare analytical and numerical gradients
        for l in range(len(self.weights)):
            print(f"Layer {l+1}")
            weight_diff = np.linalg.norm(dW_analytical[l] - dW_numerical[l])/np.linalg.norm(dW_analytical[l]+dW_numerical[l])
            bias_diff = np.linalg.norm(db_analytical[l] - db_numerical[l])/np.linalg.norm(db_analytical[l]+db_numerical[l])

            print(f"Weight difference: {weight_diff}")
            print(f"Bias difference: {bias_diff}")
        
class MLPRegressionClassification():
    def __init__(self, layers, learning_rate=0.1, epochs=1000, batch_size=32, activation='softmax', optimizer='sgd', early_stopping=False, random_state = None, wandb_log = False, print_cost_interval = None, task = 'single_classification'):
        assert activation.lower() in ['sigmoid', 'tanh', 'relu', 'linear', 'softmax'], "Invalid activation function"
        assert optimizer.lower() in ['sgd', 'batch_gd', 'mini_batch_gd'], "Invalid optimizer"
        assert task.lower() in ['single_classification', 'multi_classification', 'regression'], "Invalid task"

        if random_state:     
            np.random.seed(random_state)

        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.optimizer = optimizer
        self.early_stopping = early_stopping
        self.weights = self._init_weights()
        self.biases = self._init_biases()
        self.print_cost_interval = print_cost_interval
        self.task = task

        # For early stopping
        self.early_stopping = early_stopping
        self.patience = 10
        self.patience_counter = 0
        self.best_cost = np.inf

        self.activation_functions = {
            'sigmoid': (sigmoid, sigmoid_derivative),
            'tanh': (tanh, tanh_derivative),
            'relu': (relu, relu_derivative),
            'linear': (linear, linear_derivative),
        }

    def _init_weights(self):
        weights = []
        for i in range(len(self.layers) - 1):
            weights.append(np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2/self.layers[i]))
        return weights

    def _init_biases(self):
        biases = []
        for i in range(len(self.layers) - 1):
            biases.append(np.zeros((1, self.layers[i+1])))
        return biases
    
    def forward_propagation(self,X):
        activations = [X]
        zs = []

        # Hidden layers can use any activation function
        for i in range(len(self.weights)-1):
            W = self.weights[i]
            b = self.biases[i]
            z = np.dot(activations[-1],W) + b
            zs.append(z)
            A = self.activation_functions[self.activation][0](z)
            activations.append(A)

        # Output layer uses softmax activation function if multiclass otherwise sigmoid
        W = self.weights[-1]
        b = self.biases[-1]
        z = np.dot(activations[-1],W) + b
        zs.append(z)

        if self.task == 'single_classification':
            A = softmax(z)
        elif self.task == 'multi_classification':
            A = sigmoid(z)
        elif self.task == 'regression':
            A = z
     
        activations.append(A)
        return activations, zs
    
    def backpropagation(self, activations, zs, y):
        dW = [np.zeros(w.shape) for w in self.weights]
        db = [np.zeros(b.shape) for b in self.biases]

        if self.task == 'single_classification' or self.task == 'regression':
            delta = activations[-1] - y
        elif self.task == 'multi_classification':
            delta = (activations[-1] - y) * self.activation_functions['sigmoid'][1](zs[-1])
        
        db[-1] = np.sum(delta, axis=0, keepdims=True) 
        dW[-1] = np.dot(activations[-2].T,delta)

        for i in range(len(self.weights)-2, -1, -1):
            delta = np.dot(delta, self.weights[i+1].T) * self.activation_functions[self.activation][1](zs[i])
            activations[i] = activations[i].reshape(-1,self.layers[i])
            dW[i] = np.dot(activations[i].T, delta)
            db[i] = np.sum(delta, axis=0, keepdims=True)

        return dW,db
    
    def update_parameters(self, dW, db):
        for i in range(len(self.weights)):      
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        costs = []
        for epoch in range(self.epochs):
            if self.optimizer == 'sgd':
                self._sgd(X_train, y_train)
            elif self.optimizer == 'batch_gd':
                self._batch_gd(X_train, y_train)
            elif self.optimizer == 'mini_batch_gd':
                self._mini_batch_gd(X_train, y_train)

            if X_val is not None and y_val is not None:
                val_cost = self._cost(X_val, y_val)

            # If early stopping is enabled, check the validation cost
            if self.early_stopping and X_val is not None and y_val is not None:
                # Check if validation cost has improved
                if val_cost < self.best_cost:
                    self.best_cost = val_cost
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                # If patience is exhausted, stop training
                if self.patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch}')
                    break

            cost = self._cost(X_train, y_train)
            costs.append(cost)

            if self.print_cost_interval and epoch % self.print_cost_interval == 0:
                print(f"Cost at epoch {epoch}: {cost}")

        return costs
    
    def _sgd(self, X_train, y_train):
        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)
            self.update_parameters(dW, db)

    def _batch_gd(self, X_train, y_train):
        dW_final = [np.zeros(w.shape) for w in self.weights]
        db_final = [np.zeros(b.shape) for b in self.biases]

        for i in range(X_train.shape[0]):
            X_sample = X_train[i]
            y_sample = y_train[i]
            activations, zs = self.forward_propagation(X_sample)
            dW, db = self.backpropagation(activations, zs, y_sample)

            for j in range(len(self.weights)):
                dW_final[j] += dW[j]
                db_final[j] += db[j]
        # Update taking the average of the gradients
        dW_final = [dW / X_train.shape[0] for dW in dW_final]
        db_final = [db / X_train.shape[0] for db in db_final]
        self.update_parameters(dW_final, db_final)

    def _mini_batch_gd(self, X_train, y_train):
        num_batches = X_train.shape[0] // self.batch_size
        for i in range(num_batches):
            dW_batch = [np.zeros(w.shape) for w in self.weights]
            db_batch = [np.zeros(b.shape) for b in self.biases]
            X_batch = X_train[i*self.batch_size:(i+1)*self.batch_size]
            y_batch = y_train[i*self.batch_size:(i+1)*self.batch_size]

            for j in range(X_batch.shape[0]):
                X_sample = X_batch[j]
                y_sample = y_batch[j]
                activations, zs = self.forward_propagation(X_sample)
                dW, db = self.backpropagation(activations, zs, y_sample)

                for k in range(len(self.weights)):
                    dW_batch[k] += dW[k]
                    db_batch[k] += db[k]
            # Update taking the average of the gradients    
            dW_batch = [dW / X_batch.shape[0] for dW in dW_batch]
            db_batch = [db / X_batch.shape[0] for db in db_batch]

            self.update_parameters(dW_batch, db_batch)   

    def gradient_checking(self,X_sample,y_sample, epsilon=1e-7):
        # Perform forward propagation to compute activations and zs
        activations, zs = self.forward_propagation(X_sample)

        # Compute analytical gradients using backpropagation
        dW_analytical, db_analytical = self.backpropagation(activations, zs, y_sample)

        # Numerical gradient checking
        dW_numerical = [np.zeros_like(w) for w in self.weights]
        db_numerical = [np.zeros_like(b) for b in self.biases]

        # Check gradients for weights
        for l in range(len(self.weights)):
            grad = np.zeros_like(self.weights[l])
            for i in range(self.weights[l].shape[0]):
                for j in range(self.weights[l].shape[1]):
                    self.weights[l][i][j] += epsilon
                    cost_plus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] -= 2 * epsilon
                    cost_minus = self._cost(X_sample, y_sample)
                    self.weights[l][i][j] += epsilon
                    grad[i][j] = (cost_plus - cost_minus) / (2 * epsilon)
            dW_numerical[l] = grad

        # Check gradients for biases
        for l in range(len(self.biases)):
            grad = np.zeros_like(self.biases[l])
            for i in range(self.biases[l].shape[0]):
                self.biases[l][i] += epsilon
                cost_plus = self._cost(X_sample, y_sample)
                self.biases[l][i] -= 2 * epsilon
                cost_minus = self._cost(X_sample, y_sample)
                self.biases[l][i] += epsilon
                grad[i] = (cost_plus - cost_minus) / (2 * epsilon)
            db_numerical[l] = grad

        # Compare analytical and numerical gradients
        for l in range(len(self.weights)):
            print(f"Layer {l+1}")
            weight_diff = np.linalg.norm(dW_analytical[l] - dW_numerical[l])/np.linalg.norm(dW_analytical[l]+dW_numerical[l])
            bias_diff = np.linalg.norm(db_analytical[l] - db_numerical[l])/np.linalg.norm(db_analytical[l]+db_numerical[l])

            print(f"Weight difference: {weight_diff}")
            print(f"Bias difference: {bias_diff}")       

    def predict(self, X_test):
        activations, _ = self.forward_propagation(X_test)

        if self.task == 'single_classification':
            return np.argmax(activations[-1],axis = 1)
        elif self.task == 'multi_classification':
            return (activations[-1] > 0.5).astype(int)
        elif self.task == 'regression':
            return activations[-1]
        
    def _cost(self, X, y):
        activations,_ = self.forward_propagation(X)

        if self.task == 'single_classification':
            return cross_entropy_loss(y, activations[-1])
        
        elif self.task == 'multi_classification':
            return binary_loss(y, activations[-1])
        
        elif self.task == 'regression':
            return np.mean((y - activations[-1])**2)
    