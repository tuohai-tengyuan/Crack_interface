"""
=============================================================================
Crack Shape Filtering Module
=============================================================================
Shape-based post-processing to filter out material junction gaps
and keep only real cracks
=============================================================================
"""

import cv2
import numpy as np
import torch
from scipy import ndimage
from skimage import measure, morphology
import matplotlib.pyplot as plt


class CrackShapeFilter:
    """
    Shape-based crack post-processing module
    Used to filter out material junction gaps and keep only real cracks
    """

    def __init__(self, min_crack_length=20, min_crack_width=2, max_crack_width=15,
                 min_aspect_ratio=3.0, max_curvature=0.8, min_area=50):
        """
        Initialize parameters

        Args:
            min_crack_length: Minimum crack length
            min_crack_width: Minimum crack width
            max_crack_width: Maximum crack width
            min_aspect_ratio: Minimum aspect ratio (length/width)
            max_curvature: Maximum curvature (for judging crack straightness)
            min_area: Minimum area
        """
        self.min_crack_length = min_crack_length
        self.min_crack_width = min_crack_width
        self.max_crack_width = max_crack_width
        self.min_aspect_ratio = min_aspect_ratio
        self.max_curvature = max_curvature
        self.min_area = min_area

    def preprocess_prediction(self, prediction, threshold=0.5):
        """
        Preprocess prediction result

        Args:
            prediction: Model prediction result (H, W) or (1, H, W)
            threshold: Binarization threshold

        Returns:
            binary_mask: Binarized mask
        """
        if isinstance(prediction, torch.Tensor):
            prediction = prediction.detach().cpu().numpy()

        if prediction.ndim == 3:
            prediction = prediction.squeeze()

        prediction = np.clip(prediction, 0, 1)
        binary_mask = (prediction > threshold).astype(np.uint8)

        return binary_mask

    def analyze_crack_shape(self, binary_mask):
        """
        Analyze crack shape features

        Args:
            binary_mask: Binarized mask

        Returns:
            crack_features: List of crack features
        """
        # Morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)

        # Connected component analysis
        labeled_mask = measure.label(cleaned_mask)
        regions = measure.regionprops(labeled_mask)

        crack_features = []

        for region in regions:
            if region.area < self.min_area:
                continue

            # Get bounding box
            minr, minc, maxr, maxc = region.bbox
            height = maxr - minr
            width = maxc - minc

            # Calculate aspect ratio
            aspect_ratio = max(height, width) / min(height, width) if min(height, width) > 0 else 0

            # Calculate area
            area = region.area

            # Calculate perimeter
            perimeter = region.perimeter

            # Calculate circularity (for judging shape regularity)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0

            # Calculate equivalent diameter
            equivalent_diameter = region.equivalent_diameter

            # Calculate skeleton length (for judging crack continuity)
            skeleton = morphology.skeletonize(region.image)
            skeleton_length = np.sum(skeleton)

            # Calculate crack width (by area divided by skeleton length)
            crack_width = area / skeleton_length if skeleton_length > 0 else 0

            # Calculate curvature (by boundary point changes)
            coords = region.coords
            if len(coords) > 10:
                curvature = self._calculate_curvature(coords)
            else:
                curvature = 0

            feature = {
                'bbox': (minr, minc, maxr, maxc),
                'area': area,
                'perimeter': perimeter,
                'aspect_ratio': aspect_ratio,
                'circularity': circularity,
                'equivalent_diameter': equivalent_diameter,
                'skeleton_length': skeleton_length,
                'crack_width': crack_width,
                'curvature': curvature,
                'region': region
            }

            crack_features.append(feature)

        return crack_features

    def _calculate_curvature(self, coords):
        """
        Calculate boundary curvature

        Args:
            coords: Boundary coordinate points

        Returns:
            curvature: Average curvature
        """
        if len(coords) < 3:
            return 0

        # Simplified curvature calculation
        angles = []
        for i in range(1, len(coords) - 1):
            p1 = coords[i - 1]
            p2 = coords[i]
            p3 = coords[i + 1]

            # Calculate vectors
            v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
            v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

            # Calculate angle
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            angles.append(angle)

        if angles:
            return np.mean(angles)
        return 0

    def filter_cracks(self, crack_features):
        """
        Filter cracks based on shape features

        Args:
            crack_features: List of crack features

        Returns:
            valid_cracks: Valid crack features
        """
        valid_cracks = []

        for feature in crack_features:
            # Check aspect ratio
            if feature['aspect_ratio'] < self.min_aspect_ratio:
                continue

            # Check crack width
            if (feature['crack_width'] < self.min_crack_width or
                    feature['crack_width'] > self.max_crack_width):
                continue

            # Check curvature (cracks should be relatively straight)
            if feature['curvature'] > self.max_curvature:
                continue

            # Check circularity (cracks should not be too circular)
            if feature['circularity'] > 0.3:
                continue

            # Check skeleton length (cracks should have sufficient continuity)
            if feature['skeleton_length'] < self.min_crack_length:
                continue

            valid_cracks.append(feature)

        return valid_cracks

    def create_filtered_mask(self, binary_mask, valid_cracks):
        """
        Create new mask based on filtering results

        Args:
            binary_mask: Original binarized mask
            valid_cracks: Valid crack features

        Returns:
            filtered_mask: Filtered mask
        """
        filtered_mask = np.zeros_like(binary_mask)

        for crack in valid_cracks:
            minr, minc, maxr, maxc = crack['bbox']
            region_mask = crack['region'].image
            filtered_mask[minr:maxr, minc:maxc] = region_mask

        return filtered_mask

    def post_process(self, prediction, threshold=0.5):
        """
        Complete post-processing pipeline

        Args:
            prediction: Model prediction result
            threshold: Binarization threshold

        Returns:
            filtered_prediction: Filtered prediction result
            debug_info: Debug information
        """
        # Preprocess
        binary_mask = self.preprocess_prediction(prediction, threshold)

        # Analyze shape
        crack_features = self.analyze_crack_shape(binary_mask)

        # Filter cracks
        valid_cracks = self.filter_cracks(crack_features)

        # Create filtered mask
        filtered_mask = self.create_filtered_mask(binary_mask, valid_cracks)

        # Debug information
        debug_info = {
            'total_cracks': len(crack_features),
            'valid_cracks': len(valid_cracks),
            'crack_features': crack_features,
            'valid_crack_features': valid_cracks
        }

        return filtered_mask, debug_info

    def visualize_results(self, original_prediction, filtered_prediction, debug_info=None):
        """
        Visualize results

        Args:
            original_prediction: Original prediction result
            filtered_prediction: Filtered prediction result
            debug_info: Debug information
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original prediction
        axes[0].imshow(original_prediction, cmap='gray')
        axes[0].set_title('Original Prediction')
        axes[0].axis('off')

        # Filtered prediction
        axes[1].imshow(filtered_prediction, cmap='gray')
        axes[1].set_title('Filtered Prediction')
        axes[1].axis('off')

        # Difference map
        diff = original_prediction.astype(float) - filtered_prediction.astype(float)
        axes[2].imshow(diff, cmap='RdBu', vmin=-1, vmax=1)
        axes[2].set_title('Difference (Red: Removed, Blue: Kept)')
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()

        # Print statistics
        if debug_info:
            print(f"Total cracks detected: {debug_info['total_cracks']}")
            print(f"Valid cracks after filtering: {debug_info['valid_cracks']}")
            print(f"Filtering rate: {1 - debug_info['valid_cracks'] / debug_info['total_cracks']:.2%}")


# Enhanced DeepCrack Model with shape filtering
class EnhancedDeepCrackModel:
    """
    Enhanced DeepCrack model with integrated shape filtering
    """

    def __init__(self, deepcrack_model, shape_filter_params=None):
        """
        Initialize enhanced model

        Args:
            deepcrack_model: Original DeepCrack model
            shape_filter_params: Shape filtering parameters
        """
        self.deepcrack_model = deepcrack_model

        if shape_filter_params is None:
            shape_filter_params = {
                'min_crack_length': 20,
                'min_crack_width': 2,
                'max_crack_width': 15,
                'min_aspect_ratio': 3.0,
                'max_curvature': 0.8,
                'min_area': 50
            }

        self.shape_filter = CrackShapeFilter(**shape_filter_params)

    def predict_with_shape_filter(self, input_data, threshold=0.5):
        """
        Predict with shape filtering

        Args:
            input_data: Input data
            threshold: Binarization threshold

        Returns:
            filtered_prediction: Filtered prediction result
            original_prediction: Original prediction result
            debug_info: Debug information
        """
        # Get original prediction
        self.deepcrack_model.set_input(input_data)
        self.deepcrack_model.forward()

        # Get fused output
        original_prediction = self.deepcrack_model.fused.squeeze().detach().cpu().numpy()

        # Apply shape filtering
        filtered_prediction, debug_info = self.shape_filter.post_process(
            original_prediction, threshold
        )

        return filtered_prediction, original_prediction, debug_info

    def batch_predict_with_filter(self, dataloader, threshold=0.5):
        """
        Batch predict with filtering

        Args:
            dataloader: Data loader
            threshold: Binarization threshold

        Returns:
            results: List of prediction results
        """
        results = []

        for batch in dataloader:
            filtered_pred, original_pred, debug_info = self.predict_with_shape_filter(
                batch, threshold
            )

            results.append({
                'filtered_prediction': filtered_pred,
                'original_prediction': original_pred,
                'debug_info': debug_info,
                'image_path': batch.get('A_paths', 'unknown')
            })

        return results
