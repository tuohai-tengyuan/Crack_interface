# Crack Detection - Road Crack Detection System

A comprehensive road crack detection system integrating multiple deep learning models and morphological processing methods.

## Project Introduction

This project implements three main crack detection methods:
1. **DeepCrack** - HED-style multi-scale crack segmentation
2. **MobileNet Two-Stage Method** - Classification + Segmentation two-stage detection
3. **Morphological Post-processing** - Pure image processing methods for removing false detections

## Project Structure

```
Crack_interface/
├── morphological/          # Morphological methods (pure image processing)
│   ├── projection.py        # Projection-based seam filtering
│   ├── crack_shape.py      # Shape-based filtering
│   ├── crack_mapping.py    # Crack visualization mapping
│   ├── filter.py           # Connected component filtering
│   └── clear.py            # Morphological operations
│
├── unet/                   # U-Net methods
│   ├── simple_unet.py      # Simple U-Net model
│   ├── transunet.py        # TransUNet model
│   └── unet_train.py       # U-Net training script
│
├── mobilenet/              # MobileNet methods
│   ├── mobilenet_classifier.py    # Crack classification model
│   ├── mobilenet_segmentation.py  # MobileNet segmentation model
│   └── two_stage_pipeline.py      # Two-stage detection pipeline
│
├── utils/                  # Utilities and model library
│   ├── models/            # Deep learning models
│   │   ├── deepcrack_model.py    # DeepCrack model
│   │   ├── deepcrack_networks.py # DeepCrack network
│   │   ├── roadnet_model.py      # RoadNet model
│   │   └── networks.py           # Network utilities
│   ├── inference_utils.py        # Inference utilities
│   └── cv2_utils.py             # OpenCV helper functions
│
├── datasets/               # Dataset directory structure documentation
│
├── main_inference.py      # Main inference script
├── config.py              # Configuration file
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## Installation

### 1. Clone the Project
```bash
git clone https://github.com/your_username/Crack_interface.git
cd Crack_interface
```

### 2. Create Virtual Environment (Recommended)
```bash
conda create -n crack_detection python=3.8
conda activate crack_detection
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install PyTorch (with CUDA support, recommended)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### Method 1: Using Main Inference Script

```bash
# DeepCrack method
python main_inference.py --input photo/test.jpg --method deepcrack --output results/

# MobileNet two-stage method
python main_inference.py --input photo/test.jpg --method mobilenet --output results/

# Morphological post-processing
python main_inference.py --input photo/test.jpg --method morphological --output results/

# Complete pipeline
python main_inference.py --input photo/test.jpg --method all --output results/
```

### Method 2: Using Python API

```python
import cv2
from mobilenet import TwoStageCrackDetector

# Load detector
detector = TwoStageCrackDetector(
    classifier_path='checkpoints/stage1_classifier.pth',
    segmentation_path='checkpoints/stage2_segmentation.pth'
)

# Detect cracks
image = cv2.imread('photo/test.jpg')
result = detector.detect(image)

print(f"Has crack: {result['has_crack']}")
print(f"Crack ratio: {result['crack_ratio']}")
```

## Main Features

### 1. Morphological Methods (`morphological/`)

- `remove_structural_gaps_by_projection()` - Projection-based structural gap removal
- `remove_rectangular_gaps()` - LSD-based rectangular gap removal
- `CrackShapeFilter` - Shape-based crack filtering
- `map_cracks_to_original_color()` - Crack visualization

### 2. U-Net Methods (`unet/`)

- `SimpleUNet` - Simple U-Net for crack/seam multi-classification
- `TransUNet` - TransUNet hybrid architecture
- Training scripts support

### 3. MobileNet Methods (`mobilenet/`)

- `CrackClassifier` - Crack binary classification model
- `ImprovedMobileNetV2Segmentation` - Improved MobileNetV2 segmentation model
- `TwoStageCrackDetector` - Complete two-stage detection pipeline

## Dataset Preparation

Please organize your dataset as follows:

```
datasets/
├── DeepCrack/              # DeepCrack original dataset
│   ├── train_img/          # Training images
│   ├── train_lab/          # Training labels
│   ├── test_img/           # Test images
│   └── test_lab/           # Test labels
│
├── classification/          # Classification dataset
│   ├── Positive/          # Positive samples (has crack)
│   └── Negative/          # Negative samples (no crack)
│
└── unet_dataset/           # U-Net training dataset
    ├── img/                # Training images
    └── label/              # Training labels
```

**Label Encoding:**
- Black (0,0,0) - Background
- Red (255,0,0) - Crack
- Green (0,255,0) - Gap/Seam

## Model Training

### MobileNet Two-Stage Training

```bash
# Stage 1: Classification model training
python mobilenet/mobilenet_classifier.py \
    --positive_dir datasets/classification/Positive \
    --negative_dir datasets/classification/Negative \
    --output_dir checkpoints/stage1_classifier

# Stage 2: Segmentation model training
python mobilenet/mobilenet_segmentation.py \
    --train_img datasets/DeepCrack/train_img \
    --train_label datasets/DeepCrack/train_lab \
    --test_img datasets/DeepCrack/test_img \
    --test_label datasets/DeepCrack/test_lab \
    --output_dir checkpoints/stage2_segmentation
```

### U-Net Training

```bash
python unet/unet_train.py \
    --img_dir datasets/unet_dataset/img \
    --label_dir datasets/unet_dataset/label \
    --output_dir models/crack_unet.pth
```

## Current Challenges and Future Directions

### The Gap Detection Problem

This project addresses not only crack detection but also **structural seam/gap removal**, which is a relatively unexplored research area. Unlike traditional crack detection where extensive public datasets exist (such as DeepCrack, CFD, CRACK500), the detection and removal of structural gaps presents unique challenges:

1. **Limited Public Datasets**: There is a significant lack of publicly available datasets specifically for structural seam/gap detection. Most existing road surface datasets focus on crack segmentation without distinguishing between cracks and structural gaps.

2. **Domain-Specific Characteristics**: Structural seams have distinct visual characteristics:
   - Often appear as rectangular or linear regions
   - Located near road boundaries or construction joints
   - Have different texture patterns compared to cracks

3. **Annotation Challenges**: Distinguishing between cracks and structural gaps requires domain expertise, making dataset creation labor-intensive and costly.

### Call for Contributions

We welcome contributions from the research community to help advance this field:

1. **Dataset Contribution**: If you have collected road surface images with crack and gap annotations, we would be grateful for your contribution to expand our training data.

2. **Algorithm Improvement**: We encourage researchers to:
   - Improve the morphological filtering methods
   - Develop better feature extraction techniques for gap detection
   - Create more sophisticated post-processing pipelines

3. **Benchmarking**: Help establish evaluation benchmarks for gap detection by:
   - Creating standardized test sets
   - Defining metrics specific to gap removal quality

4. **Real-World Testing**: Test the models on diverse road conditions from different geographic regions and climates.

### Research Potential

This field offers significant research opportunities:
- Multi-task learning for simultaneous crack and gap detection
- Domain adaptation for different road surfaces
- Self-supervised pre-training on unlabeled road images
- Real-time inference optimization for mobile deployment

## Code Source Acknowledgment

Project code sources:
- **DeepCrack Model** - Based on paper "DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation" (https://www.sciencedirect.com/science/article/pii/S0925231219300566)
- **Other Model Architectures** - Based on standard deep learning model improvements

## License

MIT License

## Citation

If this project has been helpful for your research, please cite:

```bibtex
@software{crack_detection,
  title={Crack Detection System},
  author={Your Name},
  year={2024},
  url={https://github.com/your_username/Crack_interface}
}
```

## Contact

For questions or suggestions, please submit an Issue.
