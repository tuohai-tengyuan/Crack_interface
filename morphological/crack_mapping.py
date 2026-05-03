"""
=============================================================================
Crack-to-Original-Image Mapping Visualization Module
=============================================================================
Maps crack detection results to original images for visualization
=============================================================================
"""

from PIL import Image
import numpy as np
import cv2


def map_cracks_overlay(original_img, crack_mask, crack_color=(255, 0, 0)):
    """Simple overlay method"""
    original_array = np.array(original_img)

    if original_array.ndim == 2:
        original_array = np.stack([original_array] * 3, axis=-1)

    mask_3d = np.stack([crack_mask] * 3, axis=-1)
    result = original_array.copy()
    result[mask_3d == 1] = crack_color
    return Image.fromarray(result)


def map_cracks_highlight(original_img, crack_mask, crack_color=(255, 0, 0)):
    """Highlight method, preserving original image details"""
    original_array = np.array(original_img)

    if original_array.ndim == 2:
        original_array = np.stack([original_array] * 3, axis=-1)

    result = original_array.copy()

    for i in range(3):
        result[:, :, i] = np.where(crack_mask == 1,
                                   crack_color[i],
                                   result[:, :, i])
    return Image.fromarray(result)


def map_cracks_contour(original_img, crack_mask, crack_color=(255, 0, 0), thickness=2):
    """Show only crack contours"""
    original_array = np.array(original_img)

    if original_array.ndim == 2:
        original_array = np.stack([original_array] * 3, axis=-1)

    contours, _ = cv2.findContours(crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = original_array.copy()
    cv2.drawContours(result, contours, -1, crack_color, thickness)
    return Image.fromarray(result)


def map_cracks_blend(original_img, crack_mask, crack_color=(255, 0, 0), alpha=0.6):
    """Blend mode, preserving original texture"""
    original_array = np.array(original_img).astype(np.float32)

    if original_array.ndim == 2:
        original_array = np.stack([original_array] * 3, axis=-1)

    mask_3d = np.stack([crack_mask] * 3, axis=-1).astype(np.float32)

    result = original_array.copy()
    for i in range(3):
        result[:, :, i] = (1 - alpha) * result[:, :, i] + alpha * crack_color[i] * mask_3d[:, :, i]

    return Image.fromarray(result.astype(np.uint8))


def map_cracks_enhanced(original_img, crack_mask, crack_color=(255, 0, 0)):
    """Enhanced display with more prominent cracks"""
    original_array = np.array(original_img)

    if original_array.ndim == 2:
        original_array = np.stack([original_array] * 3, axis=-1)

    result = original_array.copy()

    # Increase brightness in crack regions
    for i in range(3):
        result[:, :, i] = np.where(crack_mask == 1,
                                   np.clip(result[:, :, i] * 1.5, 0, 255),
                                   result[:, :, i])

    # Add red border
    kernel = np.ones((3, 3), np.uint8)
    dilated_mask = cv2.dilate(crack_mask, kernel, iterations=1)
    border_mask = dilated_mask - crack_mask

    for i in range(3):
        result[:, :, i] = np.where(border_mask == 1,
                                   crack_color[i],
                                   result[:, :, i])

    return Image.fromarray(result)


def map_cracks_to_original_color(original_img, crack_mask, method='overlay',
                                 crack_color=(255, 0, 0), alpha=0.7):
    """
    Unified mapping function
    
    Args:
        original_img: Original image
        crack_mask: Crack mask
        method: Visualization method ('overlay', 'highlight', 'contour', 'blend', 'enhanced')
        crack_color: Crack color
        alpha: Transparency for blend mode
    
    Returns:
        Visualized image
    """
    # Ensure mask format is correct
    if crack_mask.max() > 1:
        crack_mask = crack_mask / 255.0
    crack_mask = (crack_mask > 0.5).astype(np.uint8)
    
    # Get original image size
    if isinstance(original_img, Image.Image):
        original_size = original_img.size  # (width, height)
    else:
        original_size = (original_img.shape[1], original_img.shape[0])  # (width, height)
    
    # Adjust mask size to match original image
    if crack_mask.shape != (original_size[1], original_size[0]):
        crack_mask_resized = cv2.resize(crack_mask, (original_size[0], original_size[1]), 
                                       interpolation=cv2.INTER_NEAREST)
    else:
        crack_mask_resized = crack_mask

    if method == 'overlay':
        return map_cracks_overlay(original_img, crack_mask_resized, crack_color)
    elif method == 'highlight':
        return map_cracks_highlight(original_img, crack_mask_resized, crack_color)
    elif method == 'contour':
        return map_cracks_contour(original_img, crack_mask_resized, crack_color)
    elif method == 'blend':
        return map_cracks_blend(original_img, crack_mask_resized, crack_color, alpha)
    elif method == 'enhanced':
        return map_cracks_enhanced(original_img, crack_mask_resized, crack_color)
