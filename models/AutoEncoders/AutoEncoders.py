import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.MLP.MLP import MLPRegression

class AutoEncoder:
    def __init__(self, input_dim, hidden_layers, latent_dim, learning_rate=0.01, epochs=100):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.layers = [input_dim] + hidden_layers + [latent_dim] + hidden_layers[::-1] + [input_dim]

        self.encoder = MLPRegression(activation='sigmoid',
                                    layers=self.layers, 
                                    learning_rate=learning_rate, 
                                    epochs=epochs, 
                                    print_cost_interval=10, 
                                    random_state=42,
                                    optimizer='mini_batch_gd',
                                    batch_size=256)        
        
    def fit(self, X):
        self.encoder.fit(X, X, None,None)

    def get_latent(self, X):
        activations,_ = self.encoder.forward_propagation(X)
        latent_dim_index = len(self.layers)//2
        return activations[latent_dim_index]
    
    def get_reconstructed(self, X):
        return self.encoder.predict(X)
    