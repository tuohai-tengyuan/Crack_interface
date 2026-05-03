"""
=============================================================================
Morphological Operation Helper Module
=============================================================================
Provides various morphological operation helper functions
=============================================================================
"""

import cv2
import numpy as np


def morphological_close(mask, kernel_size=5):
    """
    Closing operation: dilate then erode, to fill small holes in cracks
    
    Args:
        mask: Binary mask
        kernel_size: Kernel size
    
    Returns:
        Processed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def morphological_open(mask, kernel_size=5):
    """
    Opening operation: erode then dilate, to remove small noise points
    
    Args:
        mask: Binary mask
        kernel_size: Kernel size
    
    Returns:
        Processed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def morphological_dilate(mask, kernel_size=5, iterations=1):
    """
    Dilation operation: expand crack regions
    
    Args:
        mask: Binary mask
        kernel_size: Kernel size
        iterations: Number of iterations
    
    Returns:
        Processed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel, iterations=iterations)


def morphological_erode(mask, kernel_size=5, iterations=1):
    """
    Erosion operation: shrink crack regions
    
    Args:
        mask: Binary mask
        kernel_size: Kernel size
        iterations: Number of iterations
    
    Returns:
        Processed mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.erode(mask, kernel, iterations=iterations)


def get_skeleton(mask):
    """
    Get skeleton of binary image
    
    Args:
        mask: Binary mask
    
    Returns:
        Skeleton image
    """
    from skimage import morphology
    skeleton = morphology.skeletonize(mask > 0)
    return (skeleton * 255).astype(np.uint8)


def remove_small_holes(mask, min_hole_size=50):
    """
    Fill holes smaller than specified size
    
    Args:
        mask: Binary mask
        min_hole_size: Minimum hole size
    
    Returns:
        Processed mask
    """
    from scipy import ndimage
    
    # Invert mask
    inverted = 255 - mask
    
    # Label connected components
    labeled, num_features = ndimage.label(inverted > 0)
    
    # Fill small holes
    for i in range(1, num_features + 1):
        component_size = np.sum(labeled == i)
        if component_size < min_hole_size:
            mask[labeled == i] = 255
    
    return mask
