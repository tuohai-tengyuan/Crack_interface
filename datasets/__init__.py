"""
=============================================================================
Dataset Directory Structure
=============================================================================
This module documents the recommended dataset directory structure
and defines path constants for common dataset locations.
=============================================================================
"""

import os

# Base paths (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset base directory
DATASETS_DIR = os.path.join(PROJECT_ROOT, 'datasets')

# Common dataset paths
DEEP_CRACK_DIR = os.path.join(DATASETS_DIR, 'DeepCrack')
CLASSIFICATION_DIR = os.path.join(DATASETS_DIR, 'classification')
UNET_DATASET_DIR = os.path.join(DATASETS_DIR, 'unet_dataset')

# DeepCrack subdirectories
DEEP_CRACK_TRAIN_IMG = os.path.join(DEEP_CRACK_DIR, 'train_img')
DEEP_CRACK_TRAIN_LAB = os.path.join(DEEP_CRACK_DIR, 'train_lab')
DEEP_CRACK_TEST_IMG = os.path.join(DEEP_CRACK_DIR, 'test_img')
DEEP_CRACK_TEST_LAB = os.path.join(DEEP_CRACK_DIR, 'test_lab')

# Classification subdirectories
CLASSIFICATION_POSITIVE = os.path.join(CLASSIFICATION_DIR, 'Positive')
CLASSIFICATION_NEGATIVE = os.path.join(CLASSIFICATION_DIR, 'Negative')

# U-Net dataset subdirectories
UNET_IMG_DIR = os.path.join(UNET_DATASET_DIR, 'img')
UNET_LABEL_DIR = os.path.join(UNET_DATASET_DIR, 'label')


def get_dataset_path(dataset_name='DeepCrack'):
    """
    Get dataset path by name
    
    Args:
        dataset_name: Name of the dataset ('DeepCrack', 'classification', 'unet')
    
    Returns:
        Dataset path
    """
    paths = {
        'DeepCrack': DEEP_CRACK_DIR,
        'classification': CLASSIFICATION_DIR,
        'unet': UNET_DATASET_DIR
    }
    return paths.get(dataset_name, DATASETS_DIR)


# Recommended Dataset Directory Structure:
# ======================================
#
# datasets/
# |
# ├── DeepCrack/                    # Original DeepCrack dataset
# │   ├── train_img/               # Training images (*.jpg)
# │   ├── train_lab/               # Training labels (*.png)
# │   ├── test_img/                # Test images (*.jpg)
# │   └── test_lab/                # Test labels (*.png)
# │
# ├── classification/                # Binary classification dataset
# │   ├── Positive/                # Positive samples with cracks (*.jpg)
# │   └── Negative/                # Negative samples without cracks (*.jpg)
# │
# ├── unet_dataset/                 # U-Net segmentation dataset
# │   ├── img/                     # Training images (*.jpg)
# │   └── label/                   # Multi-class labels (*.png)
# │       # Label encoding:
# │       # Black (0,0,0) - Background
# │       # Red (255,0,0) - Crack
# │       # Green (0,255,0) - Gap/Seam
# │
# └── custom_dataset/              # Your custom dataset
#     ├── images/
#     └── annotations/
