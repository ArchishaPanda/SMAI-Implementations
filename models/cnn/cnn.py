import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class CNN(nn.Module):
    def __init__(self,task='classification',num_classes=4, num_conv_layers=3, dropout_rate=0.5, kernel_size = 3, stride = 1, padding = 1):
        super(CNN, self).__init__()

        assert task in ['classification', 'regression'], "Task must be either 'classification' or 'regression'"
        assert 1 <= num_conv_layers <= 3, "num_conv_layers must be between 1 and 3"

        self.task = task
        self.num_classes = num_classes
        self.num_conv_layers = num_conv_layers
        
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=kernel_size, stride=stride, padding=padding)
        self.batchnorm1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(2)
        
        if self.num_conv_layers >= 2:
            self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=kernel_size, stride=stride, padding=padding)
            self.batchnorm2 = nn.BatchNorm2d(32)
            self.maxpool2 = nn.MaxPool2d(2)

        if self.num_conv_layers == 3:
            self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=kernel_size, stride=stride, padding=padding)
            self.batchnorm3 = nn.BatchNorm2d(64)
            self.maxpool3 = nn.MaxPool2d(2)    

        # Fully connected layer and dropout
        self.dropout = nn.Dropout(dropout_rate)
        if self.num_conv_layers == 1:
            self.fc = nn.Linear(16 * 64 * 64, 1 if task == 'regression' else num_classes)
        elif self.num_conv_layers == 2:
            self.fc = nn.Linear(32 * 32 * 32, 1 if task == 'regression' else num_classes)
        else:
            self.fc = nn.Linear(64 * 16 * 16, 1 if task == 'regression' else num_classes)        
        
        if self.task == 'classification':
            self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)    
        x = self.batchnorm1(x) 
        x = self.relu(x)
        x = self.maxpool1(x)

        if self.num_conv_layers >= 2:
            x = self.conv2(x)
            x = self.batchnorm2(x)
            x = self.relu(x)            
            x = self.maxpool2(x)

        if self.num_conv_layers == 3:
            x = self.conv3(x)
            x = self.batchnorm3(x)
            x = self.relu(x)
            x = self.maxpool3(x)
        
        x = x.view(x.size(0), -1)  # Flatten  
        x = self.dropout(x)
        x = self.fc(x)

        if self.task == 'classification':
            x = self.softmax(x)

        return x