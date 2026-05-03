"""
=============================================================================
Inference Utilities
=============================================================================
Generic utilities for model inference and batch processing
=============================================================================
"""

import os
import torch
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm


def load_model(model_class, model_path, device='cuda', **model_kwargs):
    """
    Load model from checkpoint
    
    Args:
        model_class: Model class
        model_path: Model checkpoint path
        device: Device
        **model_kwargs: Additional model parameters
    
    Returns:
        model: Loaded model
    """
    model = model_class(**model_kwargs).to(device)
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model file {model_path} not found, using randomly initialized model")
    
    model.eval()
    return model


def batch_inference(model, image_paths, output_dir, preprocess_fn=None, postprocess_fn=None, device='cuda'):
    """
    Batch inference on images
    
    Args:
        model: Model
        image_paths: List of image paths
        output_dir: Output directory
        preprocess_fn: Preprocessing function
        postprocess_fn: Postprocessing function
        device: Device
    
    Returns:
        results: List of results
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []
    
    for img_path in tqdm(image_paths, desc='Processing'):
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Cannot read image {img_path}")
            continue
        
        # Preprocess
        if preprocess_fn:
            img_tensor = preprocess_fn(img)
        else:
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(img_tensor)
        
        # Postprocess
        if postprocess_fn:
            result = postprocess_fn(output)
        else:
            result = output.squeeze().cpu().numpy()
        
        # Save result
        basename = os.path.basename(img_path)
        output_path = os.path.join(output_dir, f"result_{basename}")
        
        if isinstance(result, np.ndarray):
            if result.max() <= 1.0:
                result = (result * 255).astype(np.uint8)
            cv2.imwrite(output_path, result)
        
        results.append({
            'input': img_path,
            'output': output_path,
            'result': result
        })
    
    return results
