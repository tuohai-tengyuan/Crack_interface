"""
=============================================================================
Morphological Methods - Crack Detection Post-processing Module
=============================================================================
This folder contains pure morphological and image processing methods for
crack detection/filtering. These methods do not rely on deep learning models.

Main Functions:
1. Projection-based structural gap removal
2. LSD-based rectangular gap detection and removal
3. Shape-based crack filtering
4. Crack-to-original-image mapping visualization

Dependencies: opencv-python, numpy, PIL, scipy, scikit-image
=============================================================================
"""

from .projection import remove_structural_gaps_by_projection, check_vertical_continuity, check_horizontal_continuity
from .crack_shape_filter_projection import remove_structural_gaps_by_projection as remove_gaps_projection
from .crack_shape_filter_LSD import remove_rectangular_gaps
from .crack_shape import CrackShapeFilter, EnhancedDeepCrackModel
from .crack_mapping import (
    map_cracks_overlay,
    map_cracks_highlight, 
    map_cracks_contour,
    map_cracks_blend,
    map_cracks_enhanced,
    map_cracks_to_original_color
)

__all__ = [
    'remove_structural_gaps_by_projection',
    'check_vertical_continuity',
    'check_horizontal_continuity',
    'remove_gaps_projection',
    'remove_rectangular_gaps',
    'CrackShapeFilter',
    'EnhancedDeepCrackModel',
    'map_cracks_overlay',
    'map_cracks_highlight',
    'map_cracks_contour',
    'map_cracks_blend',
    'map_cracks_enhanced',
    'map_cracks_to_original_color',
]
