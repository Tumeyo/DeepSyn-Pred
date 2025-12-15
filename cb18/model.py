import torch
import torch.nn as nn
import numpy as np

class FCLayer(nn.Module):
    def __init__(self, input_dim, output_dim, batchnorm=True, dropout=0.3):
        """
        Fully Connected Layer with optional BatchNorm and Dropout
        
        Args:
        - input_dim (int): Number of input features
        - output_dim (int): Number of output neurons
        - batchnorm (bool): Whether to use BatchNorm
        - dropout (float): Dropout probability
        """
        super(FCLayer, self).__init__()
        
        # Linear transformation
        self.linear = nn.Linear(input_dim, output_dim)
        
        # Optional Batch Normalization
        self.batchnorm = nn.BatchNorm1d(output_dim) if batchnorm else None
        
        # Dropout
        self.dropout = nn.Dropout(p=dropout)
        
        # Activation function
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Forward pass through the layer
        
        Args:
        - x (torch.Tensor): Input tensor
        
        Returns:
        - torch.Tensor: Output after linear transformation, normalization, dropout, and activation
        """
        # Linear transformation
        out = self.linear(x)
        
        # Batch normalization if enabled
        if self.batchnorm is not None:
            out = self.batchnorm(out)
        
        # Dropout
        out = self.dropout(out)
        
        # ReLU activation
        out = self.relu(out)
        
        return out

class SynergyNetwork(nn.Module):
    def __init__(self, input_dim, 
                 n_hidden=[256, 128], 
                 batch_norm=True, 
                 dropout=0.3, 
                 means=None, 
                 std_devs=None, 
                 V=None):
        """
        Synergy Neural Network with flexible input dimensions
        
        Args:
        - input_dim (int): Number of input features
        - n_hidden (list): Number of neurons in hidden layers
        - batch_norm (bool): Whether to use batch normalization
        - dropout (float): Dropout probability
        - means (torch.Tensor, optional): Mean values for normalization
        - std_devs (torch.Tensor, optional): Standard deviation values for normalization
        - V (torch.Tensor, optional): Transformation matrix
        """
        super(SynergyNetwork, self).__init__()
        
        # Input normalization
        self.in_norm = nn.BatchNorm1d(input_dim)
        
        # Ensure n_hidden has at least two layers
        if len(n_hidden) < 2:
            n_hidden = [256, 128]
        
        # First hidden layer
        self.layer1 = FCLayer(
            input_dim, 
            n_hidden[0], 
            batchnorm=batch_norm, 
            dropout=dropout
        )
        
        # Second hidden layer
        self.layer2 = FCLayer(
            n_hidden[0], 
            n_hidden[1], 
            batchnorm=batch_norm, 
            dropout=dropout
        )
        
        # Output layer
        self.outlayer = nn.Linear(n_hidden[1], 1)
        
        # Store normalization and transformation parameters
        self.means = means
        self.std_devs = std_devs
        self.V = V
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
        - x (torch.Tensor): Input tensor
        
        Returns:
        - torch.Tensor: Predicted output
        """
        # Apply dimensionality reduction during inference if V is provided
        if not self.training and self.V is not None:
            # Ensure input is on CPU for normalization
            x_cpu = x.cpu()
            
            # Normalize input if means and std_devs are available
            if self.means is not None and self.std_devs is not None:
                x_cpu = (x_cpu - self.means) / (self.std_devs + 1e-8)
            
            # Apply transformation matrix
            x = torch.matmul(x_cpu, self.V)
            
            # Move back to original device if needed
            if self.is_cuda:
                x = x.cuda()
        
        # Normalize input
        x = self.in_norm(x)
        
        # Pass through hidden layers
        x = self.layer1(x)
        x = self.layer2(x)
        
        # Output prediction
        return self.outlayer(x)
    
    @property
    def is_cuda(self):
        """
        Check if model is on CUDA
        
        Returns:
        - bool: Whether model is on GPU
        """
        return next(self.parameters()).is_cuda
    
    def save(self, path):
        """
        Save model to specified path
        
        Args:
        - path (str): Path to save the model
        """
        print(f'Saving model... {path}')
        torch.save(self.cpu(), path)

def create_model(input_dim, **kwargs):
    """
    Convenience function to create a SynergyNetwork model
    
    Args:
    - input_dim (int): Number of input features
    - **kwargs: Additional parameters for model initialization
    
    Returns:
    - SynergyNetwork: Initialized model
    """
    # Extract model-specific parameters
    n_hidden_1 = kwargs.get('n_hidden_1', 256)
    n_hidden_2 = kwargs.get('n_hidden_2', 128)
    batch_norm = kwargs.get('batch_norm', True)
    dropout = kwargs.get('dropout', 0.3)
    
    return SynergyNetwork(
        input_dim=input_dim,
        n_hidden=[n_hidden_1, n_hidden_2],
        batch_norm=batch_norm,
        dropout=dropout
    )