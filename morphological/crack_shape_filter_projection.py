"""
=============================================================================
Projection-based Crack Shape Filtering (Standalone Script Version)
=============================================================================
Uses horizontal and vertical projection to remove structural gaps
=============================================================================
"""

import numpy as np
from PIL import Image


def remove_structural_gaps_by_projection(mask, min_ratio=0.7, min_width=7, expand=3):
    """
    Remove structural gaps using horizontal and vertical projection,
    and expand the gap region by a few pixels left/right/up/down.
    
    Args:
        mask: 0/1 binary mask
        min_ratio: Penetration ratio threshold
        min_width: Minimum gap width (pixels)
        expand: Gap region left/right/up/down expansion pixels
    
    Returns:
        Mask after removing structural gaps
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

    # Generate vertical gap mask (with expansion)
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
                left = max(0, start - expand)
                right = min(w, i + expand)
                vgap_mask[:, left:right] = 1
    if in_gap and w - start >= min_width:
        left = max(0, start - expand)
        right = min(w, w + expand)
        vgap_mask[:, left:right] = 1

    # Generate horizontal gap mask (with expansion)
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
                top = max(0, start - expand)
                bottom = min(h, i + expand)
                hgap_mask[top:bottom, :] = 1
    if in_gap and h - start >= min_width:
        top = max(0, start - expand)
        bottom = min(h, h + expand)
        hgap_mask[top:bottom, :] = 1

    # Merge gap masks
    gap_mask = np.logical_or(vgap_mask, hgap_mask)
    mask_removed = mask.copy()
    mask_removed[gap_mask] = 0

    # Generate color visualization
    # 1. Original mask as red (crack)
    crack_color = np.zeros((h, w, 3), dtype=np.uint8)
    crack_color[mask_removed == 1] = [255, 0, 0]  # Red

    # 2. Gap mask as green (gap)
    gap_color = np.zeros((h, w, 3), dtype=np.uint8)
    gap_color[(mask == 1) & (mask_removed == 0)] = [0, 255, 0]  # Green

    # 3. Combine (red priority)
    combined_color = gap_color.copy()
    combined_color[crack_color[..., 0] == 255] = [255, 0, 0]  # Red priority

    # 4. Save color result
    Image.fromarray(combined_color).save('result_filtered_projection_color.png')

    return mask_removed
