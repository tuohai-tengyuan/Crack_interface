"""
=============================================================================
RoadNet Model
=============================================================================
Multi-task network for road surface segmentation, edge detection, 
and centerline extraction
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseModel
from .roadnet_networks import RoadNet


class RoadNetModel(BaseModel):
    """
    RoadNet model
    Multi-task learning for road surface segmentation
    """

    def __init__(self, in_channels=3, num_classes=1, pretrained=False):
        """
        Args:
            in_channels: Number of input channels
            num_classes: Number of output classes
            pretrained: Whether to use pretrained backbone
        """
        super(RoadNetModel, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.setup()

    def setup(self):
        """Initialize RoadNet"""
        self.model = RoadNet(in_channels=self.in_channels, num_classes=self.num_classes)
        self.model.to(self.device)
        self.model.eval()

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor
        
        Returns:
            Dictionary containing:
                - 'segmentation': Road surface segmentation
                - 'edge': Edge detection
                - 'centerline': Centerline extraction
                - 'fused': Fused output
        """
        outputs = self.model(x)
        
        # Apply sigmoid for binary outputs
        results = {}
        if 'seg' in outputs:
            results['segmentation'] = torch.sigmoid(outputs['seg'])
        if 'edge' in outputs:
            results['edge'] = torch.sigmoid(outputs['edge'])
        if 'centerline' in outputs:
            results['centerline'] = torch.sigmoid(outputs['centerline'])
        if 'fused' in outputs:
            results['fused'] = torch.sigmoid(outputs['fused'])
        
        return results

    def predict_segmentation(self, x):
        """Get only segmentation output"""
        results = self.forward(x)
        return results.get('segmentation', results.get('fused'))

    def predict_edge(self, x):
        """Get only edge output"""
        results = self.forward(x)
        return results.get('edge')

    def predict_centerline(self, x):
        """Get only centerline output"""
        results = self.forward(x)
        return results.get('centerline')
