"""
=============================================================================
LSD-based Rectangular Gap Detection and Removal
=============================================================================
Uses Line Segment Detector to detect large area, high aspect ratio,
and high rectangularity regions as structural gaps for removal
=============================================================================
"""

import numpy as np
from skimage import measure
import cv2


def remove_rectangular_gaps(mask, min_area=500, min_aspect=4.0, min_rectangularity=0.7, border_thr=100):
    """
    Remove structural gaps with large area, high aspect ratio, high rectangularity,
    and near border.
    
    Args:
        mask: 0/1 binary mask
        min_area: Minimum area threshold
        min_aspect: Minimum aspect ratio
        min_rectangularity: Minimum rectangularity (area/rect_area)
        border_thr: Pixels from border to be considered "near border"
    
    Returns:
        filtered_mask: Filtered mask
    """
    mask = (mask > 0).astype(np.uint8)
    labeled = measure.label(mask, connectivity=2)
    props = measure.regionprops(labeled)
    h, w = mask.shape
    filtered_mask = np.zeros_like(mask)

    for region in props:
        if region.area < min_area:
            filtered_mask[labeled == region.label] = 1
            continue
        
        # Minimum bounding rectangle
        coords = region.coords[:, ::-1]  # (x, y)
        rect = cv2.minAreaRect(coords.astype(np.float32))
        (cx, cy), (rw, rh), angle = rect
        rect_area = rw * rh
        aspect = max(rw, rh) / (min(rw, rh) + 1e-6)
        rectangularity = region.area / (rect_area + 1e-6)
        
        # Check if near border
        y_min, x_min = region.bbox[0], region.bbox[1]
        y_max, x_max = region.bbox[2], region.bbox[3]
        near_border = (x_min <= border_thr or x_max >= w - border_thr or
                       y_min <= border_thr or y_max >= h - border_thr)
        
        # If all conditions met, classify as structural gap
        if (aspect > min_aspect and rectangularity > min_rectangularity and near_border):
            continue  # Do not keep
        filtered_mask[labeled == region.label] = 1
    
    return filtered_mask
