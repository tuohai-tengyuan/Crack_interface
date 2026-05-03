"""
=============================================================================
RoadNet Network Architecture
=============================================================================
Multi-task network for road surface analysis
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class RoadEncoder(nn.Module):
    """
    RoadNet encoder
    Shared encoder for multiple tasks
    """

    def __init__(self, in_channels=3, pretrained=False):
        super(RoadEncoder, self).__init__()
        
        # Use ResNet as backbone
        resnet = torchvision.models.resnet34(pretrained=pretrained)
        
        # Initial convolution
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # ResNet layers
        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels

    def forward(self, x):
        """
        Forward pass
        
        Returns:
            Dictionary of multi-scale features
        """
        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Multi-scale features
        c1 = self.layer1(x)   # 1/4 resolution
        c2 = self.layer2(c1)  # 1/8 resolution
        c3 = self.layer3(c2)  # 1/16 resolution
        c4 = self.layer4(c3)  # 1/32 resolution
        
        return {'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4}


class TaskHead(nn.Module):
    """Task-specific prediction head"""

    def __init__(self, in_channels, out_channels=1):
        super(TaskHead, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.conv(x)


class RoadNet(nn.Module):
    """
    RoadNet
    Multi-task network for road surface analysis
    """

    def __init__(self, in_channels=3, num_classes=1, pretrained=False):
        super(RoadNet, self).__init__()
        
        # Encoder
        self.encoder = RoadEncoder(in_channels=in_channels, pretrained=pretrained)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Task-specific heads
        self.seg_head = TaskHead(32, num_classes)
        self.edge_head = TaskHead(32, 1)
        self.centerline_head = TaskHead(32, 1)
        
        # Fusion layer
        self.fusion = nn.Conv2d(32 * 3, 32, kernel_size=1)

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor
        
        Returns:
            Dictionary containing task outputs
        """
        # Encode
        features = self.encoder(x)
        
        # Decode
        x = self.decoder(features['c4'])
        
        # Task-specific predictions
        seg = self.seg_head(x)
        edge = self.edge_head(x)
        centerline = self.centerline_head(x)
        
        # Fused output
        fused = self.fusion(torch.cat([seg, edge, centerline], dim=1))
        
        return {
            'seg': seg,
            'edge': edge,
            'centerline': centerline,
            'fused': fused
        }
