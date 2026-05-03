"""
=============================================================================
OpenCV Utility Functions
=============================================================================
Helper functions for image processing and contour analysis
=============================================================================
"""

import cv2
import numpy as np
from scipy import ndimage


def find_contours(mask, min_area=10):
    """
    Find contours in binary mask
    
    Args:
        mask: Binary mask
        min_area: Minimum contour area
    
    Returns:
        contours: List of contours
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    return contours


def get_bounding_box(contour):
    """
    Get bounding box from contour
    
    Args:
        contour: Contour
    
    Returns:
        x, y, w, h: Bounding box coordinates and dimensions
    """
    x, y, w, h = cv2.boundingRect(contour)
    return x, y, w, h


def calculate_angle(contour):
    """
    Calculate main angle of contour (principal direction)
    
    Args:
        contour: Contour points
    
    Returns:
        angle: Angle in degrees
    """
    moments = cv2.moments(contour)
    if moments['m02'] == 0:
        return 0
    
    # Calculate angle using second order moments
    mu20 = moments['mu20']
    mu02 = moments['mu02']
    mu11 = moments['mu11']
    
    angle = 0.5 * np.arctan2(2 * mu11, mu20 - mu02) * 180 / np.pi
    return angle


def calculate_width(mask, contour):
    """
    Estimate average width of contour
    
    Args:
        mask: Binary mask
        contour: Contour
    
    Returns:
        width: Estimated width
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter == 0:
        return 0
    
    # Approximate width using area/perimeter
    width = 2 * area / perimeter
    return width


def skeletonize_image(mask):
    """
    Skeletonize binary mask
    
    Args:
        mask: Binary mask
    
    Returns:
        skeleton: Skeleton image
    """
    skeleton = np.zeros_like(mask)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    
    temp = mask.copy()
    while True:
        eroded = cv2.erode(temp, element)
        opened = cv2.dilate(eroded, element)
        temp_diff = cv2.subtract(temp, opened)
        skeleton = cv2.bitwise_or(skeleton, temp_diff)
        temp = eroded.copy()
        
        if cv2.countNonZero(temp) == 0:
            break
    
    return skeleton


def calculate_iou(pred_mask, gt_mask):
    """
    Calculate Intersection over Union (IoU)
    
    Args:
        pred_mask: Predicted mask
        gt_mask: Ground truth mask
    
    Returns:
        iou: IoU score
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    
    if union == 0:
        return 0
    
    iou = intersection / union
    return iou


def calculate_dice(pred_mask, gt_mask):
    """
    Calculate Dice coefficient
    
    Args:
        pred_mask: Predicted mask
        gt_mask: Ground truth mask
    
    Returns:
        dice: Dice score
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()
    
    if total == 0:
        return 0
    
    dice = 2 * intersection / total
    return dice
