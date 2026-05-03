"""
=============================================================================
Main Inference Script
=============================================================================
Integrated inference pipeline combining Morphological methods, U-Net and MobileNet

Usage:
    python main_inference.py --input photo/test.jpg --method all
    python main_inference.py --input photo/test.jpg --method mobilenet
    python main_inference.py --input photo/test.jpg --method unet
=============================================================================
"""

import os
import sys
import argparse
import io
import base64
import math
from PIL import Image
import numpy as np
import cv2
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from morphological import (
    remove_structural_gaps_by_projection,
    remove_rectangular_gaps,
    CrackShapeFilter,
    map_cracks_to_original_color
)
from unet import SimpleUNet
from mobilenet import TwoStageCrackDetector
from utils.inference_utils import inference, create_model


def parse_args():
    parser = argparse.ArgumentParser(description='Crack Detection Main Inference Script')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    parser.add_argument('--method', type=str, default='all', 
                       choices=['all', 'deepcrack', 'mobilenet', 'unet', 'morphological'],
                       help='Detection method')
    parser.add_argument('--classifier', type=str, default='checkpoints/stage1_classifier.pth', help='Classifier model path')
    parser.add_argument('--segmentation', type=str, default='checkpoints/stage2_segmentation.pth', help='Segmentation model path')
    parser.add_argument('--unet_model', type=str, default='models/crack_unet.pth', help='U-Net model path')
    parser.add_argument('--threshold', type=float, default=0.5, help='Binarization threshold')
    return parser.parse_args()


def block_inference_deepcrack(img, model, block_size=1024):
    """
    DeepCrack block-wise inference
    """
    width, height = img.size
    img_np = np.array(img)
    prob_map = np.zeros((height, width), dtype=np.float32)
    
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            y_end = min(y + block_size, height)
            x_end = min(x + block_size, width)
            block = img_np[y:y_end, x:x_end]
            block_img = Image.fromarray(block)
            imgByteArr = io.BytesIO()
            block_img.save(imgByteArr, format='png')
            bytesImg = imgByteArr.getvalue()
            
            _, visuals = inference(model, bytesImg, (x_end - x, y_end - y), 'px')
            fused = visuals['fused']
            fused = np.squeeze(fused)
            
            if fused.max() > 1:
                fused_norm = fused / 255.0
            else:
                fused_norm = fused.astype(np.float32)
            
            if fused_norm.shape != (y_end - y, x_end - x):
                fused_norm = cv2.resize(fused_norm, (x_end - x, y_end - y), interpolation=cv2.INTER_LINEAR)
            
            prob_map[y:y_end, x:x_end] = fused_norm
    
    return prob_map


def unet_remove_seams(mask, model, out_size=256):
    """
    U-Net seam removal
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    h, w = mask.shape
    n_rows = math.ceil(h / out_size)
    n_cols = math.ceil(w / out_size)
    prob_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)
    
    with torch.no_grad():
        for i in range(n_rows):
            for j in range(n_cols):
                y0, x0 = i * out_size, j * out_size
                y1 = min(y0 + out_size, h)
                x1 = min(x0 + out_size, w)
                patch = np.zeros((out_size, out_size), dtype=np.float32)
                patch[:y1 - y0, :x1 - x0] = mask[y0:y1, x0:x1]
                patch_tensor = torch.tensor(patch[None, None, ...], dtype=torch.float32).to(device)
                pred = model(patch_tensor)
                pred_mask = pred.cpu().numpy()[0, 0]
                prob_map[y0:y1, x0:x1] += pred_mask[:y1 - y0, :x1 - x0]
                count_map[y0:y1, x0:x1] += 1
    
    prob_map = prob_map / np.maximum(count_map, 1)
    return (prob_map > 0.5).astype(np.uint8)


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load image
    img = Image.open(args.input).convert('RGB')
    img_path = args.input
    
    print(f"Processing image: {img_path}")
    print(f"Image size: {img.size}")
    print(f"Using method: {args.method}")
    
    # Run inference based on method
    if args.method in ['all', 'deepcrack']:
        print("\n=== Using DeepCrack Method ===")
        try:
            from pydantic import BaseModel
            
            class Parameters(BaseModel):
                input_nc: int = 3
                output_nc: int = 3
                ngf: int = 64
                ndf: int = 64
                netG: str = 'resnet_9blocks'
                norm: str = 'instance'
                init_type: str = 'xavier'
                init_gain: float = 0.02
                display_sides: int = 1
                num_classes: int = 1
                gpu_ids: list = [0]
                isTrain: bool = False
            
            parameters = Parameters()
            model = create_model(parameters)
            
            # Block-wise inference
            prob_map = block_inference_deepcrack(img, model, block_size=1024)
            
            # Save probability map
            result_img = Image.fromarray((prob_map * 255).astype(np.uint8))
            result_img.save(os.path.join(args.output, "deepcrack_prob_map.png"))
            
            # Binarize
            binary_mask = (prob_map > args.threshold).astype(np.uint8)
            binary_mask_img = (binary_mask * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.output, "deepcrack_binary_mask.png"), binary_mask_img)
            
            print("DeepCrack results saved")
            
        except Exception as e:
            print(f"DeepCrack inference failed: {e}")
    
    if args.method in ['all', 'mobilenet']:
        print("\n=== Using MobileNet Two-Stage Method ===")
        if os.path.exists(args.classifier) and os.path.exists(args.segmentation):
            try:
                detector = TwoStageCrackDetector(args.classifier, args.segmentation)
                result = detector.detect(np.array(img)[:, :, ::-1])
                
                if result['binary_mask'] is not None:
                    cv2.imwrite(
                        os.path.join(args.output, "mobilenet_mask.png"), 
                        result['binary_mask']
                    )
                    prob_vis = (result['prob_map'] * 255).astype(np.uint8)
                    cv2.imwrite(
                        os.path.join(args.output, "mobilenet_prob.png"), 
                        prob_vis
                    )
                    print(f"Crack detected: {result['has_crack']}")
                    print("MobileNet results saved")
            except Exception as e:
                print(f"MobileNet inference failed: {e}")
        else:
            print("MobileNet model files not found, skipping")
    
    if args.method in ['all', 'unet']:
        print("\n=== Using U-Net Method ===")
        if os.path.exists(args.unet_model):
            try:
                # U-Net requires a base mask first
                # In practice, should use another model to generate segmentation results
                print("U-Net requires segmentation results from another method first")
            except Exception as e:
                print(f"U-Net inference failed: {e}")
        else:
            print("U-Net model file not found, skipping")
    
    if args.method in ['all', 'morphological']:
        print("\n=== Using Pure Morphological Method ===")
        # Morphological method requires a base mask first
        # Here we assume using DeepCrack results
        mask_path = os.path.join(args.output, "deepcrack_binary_mask.png")
        if os.path.exists(mask_path):
            binary_mask = cv2.imread(mask_path, 0)
            binary_mask = (binary_mask > 127).astype(np.uint8)
            
            # Projection filtering
            filtered_mask_pj = remove_structural_gaps_by_projection(
                binary_mask, min_ratio=0.3, min_width=7, expand=50
            )
            result_img = Image.fromarray((filtered_mask_pj * 255).astype(np.uint8))
            result_img.save(os.path.join(args.output, "morph_projection_mask.png"))
            
            # Map to original image
            mapped = map_cracks_to_original_color(img, filtered_mask_pj, method='enhanced')
            mapped.save(os.path.join(args.output, "morph_projection_result.png"))
            
            print("Morphological processing results saved")
        else:
            print("Need to run DeepCrack method first to generate base mask")
    
    print(f"\nAll results saved to: {args.output}")
    print("Done!")


if __name__ == '__main__':
    main()
