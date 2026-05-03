"""
=============================================================================
Simple U-Net Model - Multi-class Crack/Gap Segmentation
=============================================================================
Multi-class segmentation network for distinguishing cracks and gaps
=============================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import glob
import torch.nn as nn


class CrackSegDataset(Dataset):
    """Crack segmentation dataset"""
    
    def __init__(self, img_list, mask_list, out_size=256, augment=False):
        self.img_list = img_list
        self.mask_list = mask_list
        self.out_size = out_size
        self.augment = augment

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_list[idx], cv2.IMREAD_GRAYSCALE) / 255.0
        mask = cv2.imread(self.mask_list[idx], cv2.IMREAD_COLOR)

        # Process color labels
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        red_mask = np.all(mask_rgb == [255, 0, 0], axis=2)  # Crack
        green_mask = np.all(mask_rgb == [0, 255, 0], axis=2)  # Gap

        # Create multi-class mask: background=0, crack=1, gap=2
        multi_class_mask = np.zeros_like(red_mask, dtype=np.int64)
        multi_class_mask[red_mask] = 1
        multi_class_mask[green_mask] = 2

        img, multi_class_mask = self.resize_and_pad(img, multi_class_mask, self.out_size)
        if self.augment:
            img, multi_class_mask = self.augment_pair(img, multi_class_mask)
        img = np.expand_dims(img, 0)
        return torch.tensor(img, dtype=torch.float32), torch.tensor(multi_class_mask, dtype=torch.long)

    def resize_and_pad(self, img, mask, out_size):
        h, w = img.shape
        scale = out_size / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_NEAREST)
        pad_h = out_size - img.shape[0]
        pad_w = out_size - img.shape[1]
        img = np.pad(img, ((0, pad_h), (0, pad_w)), mode='constant')
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant')
        return img, mask

    def augment_pair(self, img, mask):
        if np.random.rand() > 0.5:
            img = np.flip(img, axis=1)
            mask = np.flip(mask, axis=1)
        if np.random.rand() > 0.5:
            img = np.flip(img, axis=0)
            mask = np.flip(mask, axis=0)
        k = np.random.randint(0, 4)
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
        return img.copy(), mask.copy()


class SimpleUNet(nn.Module):
    """Simple U-Net model"""
    
    def __init__(self, num_classes=3):
        super(SimpleUNet, self).__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.final = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        b = self.bottleneck(p2)
        up2 = self.up2(b)
        cat2 = torch.cat([up2, e2], dim=1)
        d2 = self.dec2(cat2)
        up1 = self.up1(d2)
        cat1 = torch.cat([up1, e1], dim=1)
        d1 = self.dec1(cat1)
        out = self.final(d1)
        return out


def train_unet(train_img_list, train_mask_list, val_img_list, val_mask_list, 
               out_size=256, batch_size=8, epochs=10, save_path='crack_unet.pth'):
    """
    Train U-Net model
    
    Args:
        train_img_list: Training image path list
        train_mask_list: Training label path list
        val_img_list: Validation image path list
        val_mask_list: Validation label path list
        out_size: Output size
        batch_size: Batch size
        epochs: Number of epochs
        save_path: Model save path
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_dataset = CrackSegDataset(train_img_list, train_mask_list, out_size=out_size, augment=True)
    val_dataset = CrackSegDataset(val_img_list, val_mask_list, out_size=out_size, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = SimpleUNet(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}")

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                loss = criterion(preds, masks)
                val_loss += loss.item()
        print(f"Epoch {epoch+1}, Val Loss: {val_loss/len(val_loader):.4f}")

        # Save model
        torch.save(model.state_dict(), save_path)
    
    return model


def evaluate_unet(model, val_loader, device='cuda'):
    """
    Evaluate U-Net model
    
    Args:
        model: Trained model
        val_loader: Validation data loader
        device: Device
    
    Returns:
        Evaluation metrics dictionary
    """
    model.eval()
    total_correct = 0
    total_pixels = 0
    
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            pred_labels = torch.argmax(preds, dim=1)
            total_correct += (pred_labels == masks).sum().item()
            total_pixels += masks.numel()
    
    accuracy = total_correct / total_pixels
    return {'accuracy': accuracy}
