"""
=============================================================================
DeepCrack Model
=============================================================================
HED-style side output model for crack segmentation
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseModel
from .deepcrack_networks import DeepCrackNet


class DeepCrackModel(BaseModel):
    """
    DeepCrack model with multi-scale side outputs
    Uses HED-style architecture for edge/crack detection
    """

    def __init__(self, in_channels=3, pretrained=False):
        """
        Args:
            in_channels: Number of input channels
            pretrained: Whether to use pretrained weights
        """
        super(DeepCrackModel, self).__init__()
        self.in_channels = in_channels
        self.pretrained = pretrained
        self.setup()

    def setup(self):
        """Initialize DeepCrack network"""
        self.model = DeepCrackNet(in_channels=self.in_channels, pretrained=self.pretrained)
        self.model.to(self.device)
        self.model.eval()

    def forward(self, x):
        """Forward pass through all side outputs"""
        outputs = self.model(x)
        
        # Store side outputs
        self.side_outputs = outputs
        
        # Return fused output (last side output)
        if isinstance(outputs, (list, tuple)):
            self.fused = outputs[-1]
            return self.fused
        return outputs

    def get_side_outputs(self):
        """Get all side outputs"""
        return self.side_outputs

    def set_input(self, input_data):
        """Set input data and preprocess"""
        if isinstance(input_data, torch.Tensor):
            self.input = input_data.to(self.device)
        else:
            self.input = torch.from_numpy(input_data).to(self.device)
        
        # Ensure 4D tensor
        if self.input.dim() == 3:
            self.input = self.input.unsqueeze(0)
        
        # Normalize to [0, 1]
        if self.input.max() > 1.0:
            self.input = self.input / 255.0
        
        # Convert to 3 channels if grayscale
        if self.input.shape[1] == 1:
            self.input = self.input.repeat(1, 3, 1, 1)
