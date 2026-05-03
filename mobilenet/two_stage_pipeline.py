"""
=============================================================================
Two-Stage Crack Detection Pipeline
=============================================================================
Combines classification and segmentation for two-stage crack detection
=============================================================================
"""

import io
import os
import math
from PIL import Image
import numpy as np
import cv2
import torch
from tqdm import tqdm
from .mobilenet_classifier import CrackClassifier
from .mobilenet_segmentation import ImprovedMobileNetV2Segmentation


class TwoStageCrackDetector:
    """
    Two-stage crack detector
    Stage 1: Classification (has crack / no crack)
    Stage 2: Pixel-level crack segmentation
    """
    
    def __init__(self, classifier_path, segmentation_path, device='cuda'):
        """
        Args:
            classifier_path: Classification model path
            segmentation_path: Segmentation model path
            device: Device ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load classifier model
        self.classifier = CrackClassifier(num_classes=2, pretrained=False)
        checkpoint = torch.load(classifier_path, map_location=self.device)
        self.classifier.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
        self.classifier.to(self.device)
        self.classifier.eval()
        
        # Load segmentation model
        self.segmentation = ImprovedMobileNetV2Segmentation(num_classes=1, pretrained=False)
        checkpoint = torch.load(segmentation_path, map_location=self.device)
        self.segmentation.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
        self.segmentation.to(self.device)
        self.segmentation.eval()
    
    def classify_image(self, image, window_size=224, stride=112, threshold=0.5):
        """
        Classify entire image (sliding window)
        
        Args:
            image: Input image
            window_size: Window size
            stride: Sliding stride
            threshold: Classification threshold
        
        Returns:
            has_crack: Whether has crack
            crack_ratio: Crack ratio
        """
        h, w = image.shape[:2]
        crack_windows = 0
        total_windows = 0
        
        transform = torch.nn.Sequential(
            torch.nn.Resize((224, 224)),
            torch.nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )
        
        for y in range(0, h - window_size + 1, stride):
            for x in range(0, w - window_size + 1, stride):
                window = image[y:y + window_size, x:x + window_size]
                window_rgb = cv2.cvtColor(window, cv2.COLOR_BGR2RGB)
                window_tensor = torch.from_numpy(window_rgb).permute(2, 0, 1).float() / 255.0
                window_tensor = transform(window_tensor).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    output = self.classifier(window_tensor)
                    prob = torch.softmax(output, dim=1)[0, 1].item()
                    if prob > threshold:
                        crack_windows += 1
                
                total_windows += 1
        
        crack_ratio = crack_windows / total_windows if total_windows > 0 else 0
        has_crack = crack_ratio > threshold
        
        return has_crack, crack_ratio
    
    def segment_image(self, image, window_size=(544, 384), overlap=0.5, threshold=0.5):
        """
        Segment entire image (sliding window)
        
        Args:
            image: Input image
            window_size: Window size
            overlap: Overlap ratio
            threshold: Binarization threshold
        
        Returns:
            prob_map: Probability map
            binary_mask: Binary mask
        """
        h, w = image.shape[:2]
        win_h, win_w = window_size
        
        step_h = int(win_h * (1 - overlap))
        step_w = int(win_w * (1 - overlap))
        
        prob_map = np.zeros((h, w), dtype=np.float32)
        count_map = np.zeros((h, w), dtype=np.float32)
        
        with torch.no_grad():
            for i in range(0, h - win_h + 1, step_h):
                for j in range(0, w - win_w + 1, step_w):
                    window = image[i:i + win_h, j:j + win_w]
                    window_rgb = cv2.cvtColor(window, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    window_tensor = torch.from_numpy(window_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
                    
                    pred = self.segmentation(window_tensor)
                    pred_prob = pred.squeeze().cpu().numpy()
                    
                    prob_map[i:i + win_h, j:j + win_w] += pred_prob
                    count_map[i:i + win_h, j:j + win_w] += 1
        
        # Average
        prob_map = np.divide(prob_map, count_map, out=np.zeros_like(prob_map), where=count_map > 0)
        binary_mask = (prob_map > threshold).astype(np.uint8) * 255
        
        return prob_map, binary_mask
    
    def detect(self, image, classify_first=True, classify_threshold=0.5, segment_threshold=0.5):
        """
        Complete detection pipeline
        
        Args:
            image: Input image
            classify_first: Whether to classify first
            classify_threshold: Classification threshold
            segment_threshold: Segmentation threshold
        
        Returns:
            result: Detection result dictionary
        """
        result = {
            'has_crack': None,
            'crack_ratio': None,
            'prob_map': None,
            'binary_mask': None
        }
        
        # Stage 1: Classification
        if classify_first:
            has_crack, crack_ratio = self.classify_image(image, threshold=classify_threshold)
            result['has_crack'] = has_crack
            result['crack_ratio'] = crack_ratio
            
            if not has_crack:
                return result
        
        # Stage 2: Segmentation
        prob_map, binary_mask = self.segment_image(image, threshold=segment_threshold)
        result['prob_map'] = prob_map
        result['binary_mask'] = binary_mask
        
        return result


def run_inference(image_path, classifier_path, segmentation_path, output_dir='results'):
    """
    Run complete inference pipeline
    
    Args:
        image_path: Input image path
        classifier_path: Classification model path
        segmentation_path: Segmentation model path
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    # Create detector
    detector = TwoStageCrackDetector(classifier_path, segmentation_path)
    
    # Run detection
    result = detector.detect(image)
    
    # Save results
    if result['binary_mask'] is not None:
        cv2.imwrite(os.path.join(output_dir, 'crack_mask.png'), result['binary_mask'])
        prob_vis = (result['prob_map'] * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, 'probability_map.png'), prob_vis)
    
    # Print results
    print(f"Detection results:")
    print(f"  - Has crack: {result['has_crack']}")
    print(f"  - Crack ratio: {result['crack_ratio']:.4f}" if result['crack_ratio'] else "  - Crack ratio: N/A")
    
    return result
