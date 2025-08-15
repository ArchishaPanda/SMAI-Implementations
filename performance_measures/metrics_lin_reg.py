import numpy as np

class MetricsLinReg():
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred

    def MSE(self):
        u = ((self.y_true - self.y_pred) ** 2)
        return np.mean(u)
    
    def standard_deviation(self):
        std_dev = np.sqrt(np.mean((self.y_true - self.y_pred) ** 2))
        return std_dev
    
    def variance(self):
        variance = np.var(self.y_true - self.y_pred)
        return variance