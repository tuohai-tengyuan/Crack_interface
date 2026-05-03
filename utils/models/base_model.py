"""
=============================================================================
Base Model Class
=============================================================================
Abstract base class providing standard interface for all models
=============================================================================
"""

import torch
import os
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """
    Abstract base class for all models
    Provides standard interface for training, evaluation, and checkpoint management
    """

    def __init__(self):
        super(BaseModel, self).__init__()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def setup(self):
        """
        Initialize model architecture
        Must be implemented by subclass
        """
        pass

    @abstractmethod
    def forward(self, x):
        """
        Forward pass
        Must be implemented by subclass
        """
        pass

    def set_input(self, input_data):
        """
        Set input data
        
        Args:
            input_data: Input data (image tensor or numpy array)
        """
        if isinstance(input_data, torch.Tensor):
            self.input = input_data.to(self.device)
        else:
            self.input = torch.from_numpy(input_data).to(self.device)

    def forward_with_input(self, input_data):
        """
        Set input and perform forward pass
        
        Args:
            input_data: Input data
        
        Returns:
            Output tensor
        """
        self.set_input(input_data)
        return self.forward(self.input)

    def save_network(self, save_path, epoch=None):
        """
        Save model checkpoint
        
        Args:
            save_path: Save path
            epoch: Current epoch number
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'epoch': epoch,
            'device': str(self.device)
        }
        
        torch.save(save_dict, save_path)
        print(f"Model saved to {save_path}")

    def load_network(self, load_path):
        """
        Load model checkpoint
        
        Args:
            load_path: Load path
        """
        if not os.path.exists(load_path):
            print(f"Warning: Checkpoint {load_path} not found")
            return False
        
        checkpoint = torch.load(load_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        print(f"Model loaded from {load_path}")
        return True

    def eval_mode(self):
        """Set model to evaluation mode"""
        self.model.eval()

    def train_mode(self):
        """Set model to training mode"""
        self.model.train()

    def to_device(self, device=None):
        """Move model to device"""
        if device is not None:
            self.device = torch.device(device)
        self.model = self.model.to(self.device)

    def update_learning_rate(self, optimizer, lr):
        """
        Update learning rate
        
        Args:
            optimizer: Optimizer
            lr: New learning rate
        """
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
