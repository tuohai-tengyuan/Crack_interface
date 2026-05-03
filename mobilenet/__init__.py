"""
=============================================================================
MobileNet Models - Crack Detection Module
=============================================================================
This folder contains MobileNetV2 architecture based crack detection models.

Main Functions:
1. Stage 1: Crack classification (has crack / no crack)
2. Stage 2: Crack segmentation (pixel-level crack detection)
3. Improved MobileNetV2 segmentation model

Model Source: Based on torchvision MobileNetV2 pretrained model improvements
=============================================================================
"""

from .mobilenet_classifier import CrackClassifier, CrackClassificationDataset, train_classifier
from .mobilenet_segmentation import (
    MobileNetV2Segmentation,
    ImprovedMobileNetV2Segmentation,
    train_mobilenet_segmentation
)
from .two_stage_pipeline import TwoStageCrackDetector, run_inference

__all__ = [
    'CrackClassifier',
    'CrackClassificationDataset',
    'train_classifier',
    'MobileNetV2Segmentation',
    'ImprovedMobileNetV2Segmentation',
    'train_mobilenet_segmentation',
    'TwoStageCrackDetector',
    'run_inference',
]
