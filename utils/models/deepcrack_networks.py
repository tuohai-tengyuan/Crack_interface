"""
=============================================================================
DeepCrack Network Architecture
=============================================================================
VGG-style backbone with HED-style multi-scale side outputs
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class VGG(nn.Module):
    """
    VGG-style feature extractor
    Based on VGG16 architecture
    """

    def __init__(self, pretrained=False):
        super(VGG, self).__init__()
        vgg = torchvision.models.vgg16(pretrained=pretrained)
        features = list(vgg.features.children())
        
        self.slice1 = nn.Sequential(*features[:4])    # 64 channels
        self.slice2 = nn.Sequential(*features[4:9])  # 128 channels
        self.slice3 = nn.Sequential(*features[9:16]) # 256 channels
        self.slice4 = nn.Sequential(*features[16:23])# 512 channels
        self.slice5 = nn.Sequential(*features[23:30])# 512 channels

    def forward(self, x):
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        h5 = self.slice5(h4)
        return h1, h2, h3, h4, h5


class SideOutput(nn.Module):
    """HED-style side output layer"""

    def __init__(self, in_channels, out_channels=1):
        super(SideOutput, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class DeepCrackNet(nn.Module):
    """
    DeepCrack network
    VGG backbone with multi-scale side outputs for crack detection
    """

    def __init__(self, in_channels=3, pretrained=False):
        super(DeepCrackNet, self).__init__()
        
        # VGG backbone
        self.vgg = VGG(pretrained=pretrained)
        
        # Side output channels
        side_channels = [64, 128, 256, 512, 512]
        
        # Side output layers
        self.side1 = SideOutput(side_channels[0])
        self.side2 = SideOutput(side_channels[1])
        self.side3 = SideOutput(side_channels[2])
        self.side4 = SideOutput(side_channels[3])
        self.side5 = SideOutput(side_channels[4])
        
        # Fusion layer
        self.fuse = nn.Conv2d(5, 1, kernel_size=1)

    def forward(self, x):
        h1, h2, h3, h4, h5 = self.vgg(x)
        
        # Side outputs with upsampling to original size
        s1 = self._upscore(self.side1(h1), x.shape[2:])
        s2 = self._upscore(self.side2(h2), x.shape[2:])
        s3 = self._upscore(self.side3(h3), x.shape[2:])
        s4 = self._upscore(self.side4(h4), x.shape[2:])
        s5 = self._upscore(self.side5(h5), x.shape[2:])
        
        # Fuse all side outputs
        fused = self.fuse(torch.cat([s1, s2, s3, s4, s5], dim=1))
        
        return [s1, s2, s3, s4, s5, fused]

    def _upscore(self, x, target_size):
        """Upsample to target size"""
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss
    Addresses class imbalance by down-weighting easy examples
    """

    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred: Predictions (before sigmoid)
            target: Ground truth (0 or 1)
        
        Returns:
            Loss value
        """
        pred = torch.sigmoid(pred)
        
        # Compute focal weights
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.gamma
        
        # Compute binary cross entropy
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Apply focal weight
        focal_loss = self.alpha * focal_weight * bce
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
