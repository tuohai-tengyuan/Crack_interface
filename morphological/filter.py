"""
=============================================================================
Connected Component Filtering Module
=============================================================================
Filter small noise regions through connected component analysis
=============================================================================
"""

import cv2
import numpy as np
from PIL import Image


def filter_small_components(mask, min_area_threshold=100):
    """
    Filter out connected components with area less than threshold
    
    Args:
        mask: Binary image (0/255)
        min_area_threshold: Minimum area threshold, connected components below this will be filtered
    
    Returns:
        Filtered mask
    """
    # Ensure mask is binary
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8) * 255

    # Find all connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Create filtered mask
    filtered_mask = np.zeros_like(mask)

    # Start from 1 (0 is background)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area_threshold:
            filtered_mask[labels == i] = 255

    return filtered_mask


def filter_by_solidity(mask, min_solidity=0.5):
    """
    Filter connected components by solidity
    
    Args:
        mask: Binary image (0/255)
        min_solidity: Minimum solidity (area/convex_hull_area)
    
    Returns:
        Filtered mask
    """
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8) * 255
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered_mask = np.zeros_like(mask)
    
    for i in range(1, num_labels):
        component_mask = (labels == i).astype(np.uint8) * 255
        contour, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contour) > 0:
            area = cv2.contourArea(contour[0])
            hull = cv2.convexHull(contour[0])
            hull_area = cv2.contourArea(hull)
            
            if hull_area > 0:
                solidity = area / hull_area
                if solidity >= min_solidity:
                    filtered_mask[labels == i] = 255
    
    return filtered_mask
