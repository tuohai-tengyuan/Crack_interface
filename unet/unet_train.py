"""
=============================================================================
U-Net Training Script
=============================================================================
Train simple U-Net for crack/gap segmentation
=============================================================================
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import glob
import torch.nn as nn
from .simple_unet import SimpleUNet, CrackSegDataset


def train_unet_main(img_dir, label_dir, output_dir='models', epochs=10, batch_size=8):
    """
    Main function for training U-Net model
    
    Args:
        img_dir: Image directory
        label_dir: Label directory
        output_dir: Output directory
        epochs: Number of epochs
        batch_size: Batch size
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Get file lists
    train_img_list = sorted(glob.glob(os.path.join(img_dir, '*.png')))
    train_mask_list = sorted(glob.glob(os.path.join(label_dir, '*.png')))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_size = 512
    
    train_dataset = CrackSegDataset(train_img_list, train_mask_list, out_size=out_size, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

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

        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(output_dir, f'crack_unet_epoch_{epoch+1}.pth'))
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(output_dir, 'crack_unet_final.pth'))
    return model
