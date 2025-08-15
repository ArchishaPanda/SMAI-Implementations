import torch
import torch.nn as nn
import torch.optim as optim

class CnnAutoencoder(nn.Module):
    def __init__(self, kernel_size = 3, num_filters = [16,32,64]):
        super(CnnAutoencoder, self).__init__()
        assert kernel_size in [3, 5, 7], "Kernel size must be 3 or 5 or 7"
        
        if kernel_size == 3:
            # Encoder: reduces the spatial dimensions of the input
            self.encoder = nn.Sequential(
                nn.Conv2d(1, num_filters[0], kernel_size=kernel_size, stride=1, padding=1),  # Output: [16, H/2, W/2]
                nn.BatchNorm2d(num_filters[0]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [16, H/2, W/2]
                nn.Conv2d(num_filters[0], num_filters[1], kernel_size=kernel_size, stride=1, padding=1), # Output: [32, H/2, W/2]
                nn.BatchNorm2d(num_filters[1]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [32, H/4, W/4]
                nn.Conv2d(num_filters[1], num_filters[2], kernel_size=kernel_size, stride=1, padding=1), # Output: [64, H/4, W/4]
                nn.BatchNorm2d(num_filters[2]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2) # Output: [64, H/8, W/8]
            )
            
            # Decoder: reconstructs the image from the compressed latent space
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(num_filters[2], num_filters[1], kernel_size=kernel_size, stride=2, padding = 1, output_padding=1), # Output: [32, H/4, W/4]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[1], num_filters[0], kernel_size=kernel_size, stride=2, output_padding=1), # Output: [16, H/2, W/2]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[0], 1, kernel_size=kernel_size, stride=2, padding = 1,output_padding=1),  # Output: [1, H, W]
                nn.Sigmoid()  # Use Sigmoid to keep pixel values between 0 and 1
            )

        elif kernel_size == 5:
            # Encoder: reduces the spatial dimensions of the input
            self.encoder = nn.Sequential(
                nn.Conv2d(1, num_filters[0], kernel_size=kernel_size, stride=1, padding=2),  # Output: [16, H/2, W/2]
                nn.BatchNorm2d(num_filters[0]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [16, H/2, W/2]
                nn.Conv2d(num_filters[0], num_filters[1], kernel_size=kernel_size, stride=1, padding=2), # Output: [32, H/2, W/2]
                nn.BatchNorm2d(num_filters[1]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [32, H/4, W/4]
                nn.Conv2d(num_filters[1], num_filters[2], kernel_size=kernel_size, stride=1, padding=2), # Output: [64, H/4, W/4]
                nn.BatchNorm2d(num_filters[2]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2) # Output: [64, H/8, W/8]
            )
            
            # Decoder: reconstructs the image from the compressed latent space
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(num_filters[2], num_filters[1], kernel_size=kernel_size, stride=2, padding = 1, output_padding=0), # Output: [32, H/4, W/4]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[1], num_filters[0], kernel_size=kernel_size, stride=2, padding = 2, output_padding=1), # Output: [16, H/2, W/2]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[0], 1, kernel_size=kernel_size, stride=2, padding = 2, output_padding=1),  # Output: [1, H, W]
                nn.Sigmoid()  # Use Sigmoid to keep pixel values between 0 and 1
            )
        
        elif kernel_size == 7:
            # Encoder: reduces the spatial dimensions of the input
            self.encoder = nn.Sequential(
                nn.Conv2d(1, num_filters[0], kernel_size=kernel_size, stride=1, padding=3),  # Output: [16, H/2, W/2]
                nn.BatchNorm2d(num_filters[0]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [16, H/2, W/2]
                nn.Conv2d(num_filters[0], num_filters[1], kernel_size=kernel_size, stride=1, padding=3), # Output: [32, H/2, W/2]
                nn.BatchNorm2d(num_filters[1]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2), # Output: [32, H/4, W/4]
                nn.Conv2d(num_filters[1], num_filters[2], kernel_size=kernel_size, stride=1, padding=3), # Output: [64, H/4, W/4]
                nn.BatchNorm2d(num_filters[2]),
                nn.ReLU(True),
                nn.MaxPool2d(kernel_size=2, stride=2) # Output: [64, H/8, W/8]
            )
            
            # Decoder: reconstructs the image from the compressed latent space
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(num_filters[2], num_filters[1], kernel_size=kernel_size, stride=2, padding = 2, output_padding=0), # Output: [32, H/4, W/4]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[1], num_filters[0], kernel_size=kernel_size, stride=2, padding = 3, output_padding=1), # Output: [16, H/2, W/2]
                nn.ReLU(True),
                nn.ConvTranspose2d(num_filters[0], 1, kernel_size=kernel_size, stride=2, padding = 3, output_padding=1),  # Output: [1, H, W]
                nn.Sigmoid()  # Use Sigmoid to keep pixel values between 0 and 1
            )
    
    def encode(self, x):
        """
        Passes input x through the encoder to produce a compressed latent representation.
        
        Args:
            x (Tensor): Input image tensor
        
        Returns:
            Tensor: Compressed latent representation of input
        """
        return self.encoder(x)
    
    def decode(self, x):
        """
        Passes the latent representation through the decoder to reconstruct the image.
        
        Args:
            x (Tensor): Latent representation
        
        Returns:
            Tensor: Reconstructed image
        """
        return self.decoder(x)
    
    def forward(self, x):
        """
        Defines the forward pass by first encoding and then decoding the input.
        
        Args:
            x (Tensor): Input image tensor
        
        Returns:
            Tensor: Reconstructed image
        """
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed
