"""
=============================================================================
MobileNet Crack Segmentation Model
=============================================================================
MobileNetV2 based pixel-level crack segmentation model
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import cv2
import numpy as np
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt


class DeepCrackSegmentationDataset(Dataset):
    """DeepCrack segmentation dataset"""
    
    def __init__(self, img_dir, label_dir, image_size=(544, 384), augment=True):
        """
        Args:
            img_dir: Image directory
            label_dir: Label directory
            image_size: Image size (width, height)
            augment: Whether to perform data augmentation
        """
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
        self.label_paths = sorted(glob.glob(os.path.join(label_dir, '*.png')))
        self.image_size = image_size
        self.augment = augment
        
        assert len(self.img_paths) == len(self.label_paths), \
            f"Image count {len(self.img_paths)} != Label count {len(self.label_paths)}"
        
        print(f"Loaded {len(self.img_paths)} segmentation pairs from {img_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        label_path = self.label_paths[idx]
        
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, self.image_size, interpolation=cv2.INTER_NEAREST)
        
        # Data augmentation
        if self.augment:
            img, label = self.augment_data(img, label)
        
        # Convert to tensor
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        
        # Process label
        label = (label > 127).astype(np.float32)
        label = torch.from_numpy(label).unsqueeze(0)
        
        return img, label

    def augment_data(self, img, label):
        # Random horizontal flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1)
            label = cv2.flip(label, 1)
        
        # Random vertical flip
        if np.random.random() > 0.5:
            img = cv2.flip(img, 0)
            label = cv2.flip(label, 0)
        
        # Random rotation
        if np.random.random() > 0.5:
            angle = np.random.choice([90, 180, 270])
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h))
            label = cv2.warpAffine(label, M, (w, h))
        
        return img, label


class MobileNetV2Segmentation(nn.Module):
    """Basic MobileNetV2 segmentation model"""
    
    def __init__(self, num_classes=1, pretrained=True):
        super(MobileNetV2Segmentation, self).__init__()

        mobilenet = models.mobilenet_v2(pretrained=pretrained)
        self.features = mobilenet.features

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1280, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, num_classes, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        out = self.decoder(features)
        return out


class ImprovedMobileNetV2Segmentation(nn.Module):
    """
    Improved MobileNetV2 segmentation model
    Features: Multi-scale feature fusion and skip connections
    """
    
    def __init__(self, num_classes=1, pretrained=True, dropout_rate=0.2):
        super(ImprovedMobileNetV2Segmentation, self).__init__()
        
        mobilenet = models.mobilenet_v2(pretrained=pretrained)
        
        # Multi-scale feature extraction
        self.layer1 = mobilenet.features[:4]   # 136x96, 24 channels
        self.layer2 = mobilenet.features[4:7]  # 68x48, 32 channels  
        self.layer3 = mobilenet.features[7:14] # 34x24, 96 channels
        self.layer4 = mobilenet.features[14:]  # 17x12, 1280 channels
        
        # Feature fusion layers
        self.fusion1 = nn.Conv2d(24, 64, 1)
        self.fusion2 = nn.Conv2d(32, 64, 1)
        self.fusion3 = nn.Conv2d(96, 64, 1)
        self.fusion4 = nn.Conv2d(1280, 64, 1)
        
        # Decoder
        self.decoder4 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate * 0.3)
        )
        
        self.decoder3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate * 0.2)
        )
        
        self.decoder2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate * 0.1)
        )
        
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.decoder0 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Final classification layer
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Multi-scale feature extraction
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        
        # Feature fusion
        f1_fused = self.fusion1(f1)
        f2_fused = self.fusion2(f2)
        f3_fused = self.fusion3(f3)
        f4_fused = self.fusion4(f4)
        
        # Decoder + skip connections
        d4 = self.decoder4(f4_fused)
        d3 = self.decoder3(torch.cat([d4, f3_fused], dim=1))
        d2 = self.decoder2(torch.cat([d3, f2_fused], dim=1))
        d1 = self.decoder1(torch.cat([d2, f1_fused], dim=1))
        d0 = self.decoder0(d1)
        
        out = self.final_conv(d0)
        return out


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, pred, target):
        bce_loss = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


class ImprovedCombinedLoss(nn.Module):
    """BCE + Dice + Focal combined loss"""
    
    def __init__(self, bce_weight=1.0, dice_weight=1.0, focal_weight=0.5):
        super(ImprovedCombinedLoss, self).__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss(alpha=1, gamma=2)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        focal_loss = self.focal(pred, target)
        
        return (self.bce_weight * bce_loss + 
                self.dice_weight * dice_loss + 
                self.focal_weight * focal_loss)


def calculate_metrics(pred, target, threshold=0.5):
    """Calculate IoU and F1 metrics"""
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    iou = intersection / (union + 1e-8)
    
    precision = intersection / (pred_binary.sum() + 1e-8)
    recall = intersection / (target.sum() + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return iou.item(), f1.item()


def train_mobilenet_segmentation(train_img_dir, train_label_dir, test_img_dir, test_label_dir, 
                               output_dir, epochs=100, batch_size=8):
    """
    Train MobileNet segmentation model
    
    Args:
        train_img_dir: Training image directory
        train_label_dir: Training label directory
        test_img_dir: Test image directory
        test_label_dir: Test label directory
        output_dir: Output directory
        epochs: Number of epochs
        batch_size: Batch size
    """
    os.makedirs(output_dir, exist_ok=True)
    
    image_size = (544, 384)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_dataset = DeepCrackSegmentationDataset(train_img_dir, train_label_dir, image_size, augment=True)
    test_dataset = DeepCrackSegmentationDataset(test_img_dir, test_label_dir, image_size, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    model = ImprovedMobileNetV2Segmentation(num_classes=1, pretrained=True, dropout_rate=0.2).to(device)
    
    criterion = ImprovedCombinedLoss(bce_weight=1.0, dice_weight=1.0, focal_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    
    best_test_iou = 0
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}'):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        scheduler.step()
        
        # Test
        model.eval()
        test_iou = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                iou, _ = calculate_metrics(outputs, labels)
                test_iou += iou
        
        test_iou /= len(test_loader)
        print(f'Epoch {epoch}: Test IoU = {test_iou:.4f}')
        
        # Save best model
        if test_iou > best_test_iou:
            best_test_iou = test_iou
            torch.save({
                'model_state_dict': model.state_dict(),
                'test_iou': best_test_iou
            }, os.path.join(output_dir, 'best_segmentation.pth'))
    
    print(f'Training complete! Best test IoU: {best_test_iou:.4f}')
    return model
