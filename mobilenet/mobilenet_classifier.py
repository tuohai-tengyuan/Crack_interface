"""
=============================================================================
MobileNet Crack Classification Model
=============================================================================
MobileNetV2 based crack binary classification model (has crack / no crack)
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


class CrackClassificationDataset(Dataset):
    """Crack classification dataset"""
    
    def __init__(self, positive_dir, negative_dir, transform=None, train=True):
        """
        Args:
            positive_dir: Positive sample directory (has crack)
            negative_dir: Negative sample directory (no crack)
            transform: Data transformation
            train: Whether it is training set
        """
        self.transform = transform
        self.train = train
        
        # Get all image paths
        positive_files = sorted(glob.glob(os.path.join(positive_dir, '*.jpg')))
        negative_files = sorted(glob.glob(os.path.join(negative_dir, '*.jpg')))
        
        # Balance dataset
        min_samples = min(len(positive_files), len(negative_files))
        
        if train:
            pos_count = int(min_samples * 0.8)
            neg_count = int(min_samples * 0.8)
        else:
            pos_count = min_samples - int(min_samples * 0.8)
            neg_count = min_samples - int(min_samples * 0.8)
            start_idx = int(min_samples * 0.8)
            positive_files = positive_files[start_idx:start_idx + pos_count]
            negative_files = negative_files[start_idx:start_idx + neg_count]
        
        if train:
            positive_files = positive_files[:pos_count]
            negative_files = negative_files[:neg_count]
        
        # Create labels: 0=negative (no crack), 1=positive (has crack)
        self.file_paths = positive_files + negative_files
        self.labels = [1] * len(positive_files) + [0] * len(negative_files)
        
        # Shuffle data
        combined = list(zip(self.file_paths, self.labels))
        np.random.shuffle(combined)
        self.file_paths, self.labels = zip(*combined)
        
        print(f"Loaded dataset: {'Training' if train else 'Validation'}")
        print(f"Positive samples: {sum(self.labels)}")
        print(f"Negative samples: {len(self.labels) - sum(self.labels)}")
        print(f"Total samples: {len(self.labels)}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)


class CrackClassifier(nn.Module):
    """MobileNetV2 based crack classifier"""
    
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super(CrackClassifier, self).__init__()
        
        # Use MobileNetV2 as backbone
        self.backbone = models.mobilenet_v2(pretrained=pretrained)
        
        # Modify classification head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.backbone.last_channel, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


def train_classifier(positive_dir, negative_dir, output_dir, epochs=30, batch_size=32):
    """
    Train crack classifier
    
    Args:
        positive_dir: Positive sample directory
        negative_dir: Negative sample directory
        output_dir: Output directory
        epochs: Number of epochs
        batch_size: Batch size
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create datasets
    train_dataset = CrackClassificationDataset(
        positive_dir, negative_dir, transform=train_transform, train=True
    )
    val_dataset = CrackClassificationDataset(
        positive_dir, negative_dir, transform=val_transform, train=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Create model
    model = CrackClassifier(num_classes=2, pretrained=True, dropout_rate=0.5).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    
    best_val_acc = 0
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}'):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        scheduler.step()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        print(f'Epoch {epoch}: Val Acc = {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_classifier.pth'))
    
    print(f'Training complete! Best validation accuracy: {best_val_acc:.2f}%')
    return model
