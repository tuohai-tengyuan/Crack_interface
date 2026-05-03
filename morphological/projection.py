"""
=============================================================================
Projection-based Structural Gap Removal Algorithm
=============================================================================
Uses horizontal and vertical projection analysis to remove structural gaps
in images (such as road markings, pavement joints, etc.)
=============================================================================
"""

import numpy as np
from PIL import Image


def remove_structural_gaps_by_projection(mask, min_ratio=0.7, min_width=7, expand=3, continuity_alpha=0.8):
    """
    Remove structural gaps using horizontal and vertical projection,
    and expand the gap region by a few pixels left/right/up/down.
    
    Args:
        mask: 0/1 binary mask
        min_ratio: Penetration ratio threshold
        min_width: Minimum gap width (pixels)
        expand: Gap region left/right/up/down expansion pixels
        continuity_alpha: Continuity detection parameter (0-1), 
                        requires continuous pixel ratio >= alpha * ratio
    
    Returns:
        mask_removed: Mask after removing structural gaps
    """
    h, w = mask.shape

    # Vertical projection
    col_sum = np.sum(mask, axis=0)
    col_threshold = min_ratio * h
    is_vgap = col_sum > col_threshold

    # Horizontal projection
    row_sum = np.sum(mask, axis=1)
    row_threshold = min_ratio * w
    is_hgap = row_sum > row_threshold

    # Generate vertical gap mask (with expansion and continuity detection)
    vgap_mask = np.zeros_like(mask)
    in_gap = False
    start = 0
    for i, val in enumerate(is_vgap):
        if val and not in_gap:
            in_gap = True
            start = i
        elif not val and in_gap:
            in_gap = False
            if i - start >= min_width:
                if check_vertical_continuity(mask, start, i, min_ratio, continuity_alpha):
                    left = max(0, start - expand)
                    right = min(w, i + expand)
                    vgap_mask[:, left:right] = 1
    if in_gap and w - start >= min_width:
        if check_vertical_continuity(mask, start, w, min_ratio, continuity_alpha):
            left = max(0, start - expand)
            right = min(w, w + expand)
            vgap_mask[:, left:right] = 1

    # Generate horizontal gap mask (with expansion and continuity detection)
    hgap_mask = np.zeros_like(mask)
    in_gap = False
    start = 0
    for i, val in enumerate(is_hgap):
        if val and not in_gap:
            in_gap = True
            start = i
        elif not val and in_gap:
            in_gap = False
            if i - start >= min_width:
                if check_horizontal_continuity(mask, start, i, min_ratio, continuity_alpha):
                    top = max(0, start - expand)
                    bottom = min(h, i + expand)
                    hgap_mask[top:bottom, :] = 1
    if in_gap and h - start >= min_width:
        if check_horizontal_continuity(mask, start, h, min_ratio, continuity_alpha):
            top = max(0, start - expand)
            bottom = min(h, h + expand)
            hgap_mask[top:bottom, :] = 1

    # Merge gap masks
    gap_mask = np.logical_or(vgap_mask, hgap_mask)
    mask_removed = mask.copy()
    mask_removed[gap_mask] = 0

    return mask_removed


def check_vertical_continuity(mask, start_col, end_col, min_ratio, alpha):
    """
    Check vertical direction continuity
    
    Args:
        mask: Input mask
        start_col, end_col: Column range
        min_ratio: Original ratio threshold
        alpha: Continuity parameter
    
    Returns:
        Whether continuity requirement is satisfied
    """
    h, w = mask.shape
    required_continuous_ratio = alpha * min_ratio

    for col in range(start_col, end_col):
        col_pixels = mask[:, col]
        total_white = np.sum(col_pixels)

        if total_white == 0:
            continue

        # Find longest continuous white segment
        max_continuous = 0
        current_continuous = 0

        for pixel in col_pixels:
            if pixel == 1:
                current_continuous += 1
                max_continuous = max(max_continuous, current_continuous)
            else:
                current_continuous = 0

        # Check if longest continuous segment meets requirement
        continuous_ratio = max_continuous / h
        if continuous_ratio < required_continuous_ratio:
            return False

    return True


def check_horizontal_continuity(mask, start_row, end_row, min_ratio, alpha):
    """
    Check horizontal direction continuity
    
    Args:
        mask: Input mask
        start_row, end_row: Row range
        min_ratio: Original ratio threshold
        alpha: Continuity parameter
    
    Returns:
        Whether continuity requirement is satisfied
    """
    h, w = mask.shape
    required_continuous_ratio = alpha * min_ratio

    for row in range(start_row, end_row):
        row_pixels = mask[row, :]
        total_white = np.sum(row_pixels)

        if total_white == 0:
            continue

        # Find longest continuous white segment
        max_continuous = 0
        current_continuous = 0

        for pixel in row_pixels:
            if pixel == 1:
                current_continuous += 1
                max_continuous = max(max_continuous, current_continuous)
            else:
                current_continuous = 0

        # Check if longest continuous segment meets requirement
        continuous_ratio = max_continuous / w
        if continuous_ratio < required_continuous_ratio:
            return False

    return True
