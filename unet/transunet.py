"""
=============================================================================
TransUNet Model - For Crack/Gap Segmentation
=============================================================================
Hybrid architecture combining Transformer and U-Net
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Patch embedding layer"""
    
    def __init__(self, in_channels=1, emb_size=256, patch_size=16, img_size=256):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        x = self.proj(x)  # (B, emb_size, H/ps, W/ps)
        x = x.flatten(2).transpose(1, 2)  # (B, N, emb_size)
        return x


class TransformerEncoder(nn.Module):
    """Transformer encoder"""
    
    def __init__(self, emb_size=256, num_heads=4, depth=2, mlp_ratio=2.0, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=emb_size,
                nhead=num_heads,
                dim_feedforward=int(emb_size * mlp_ratio),
                dropout=dropout,
                activation='gelu',
                batch_first=True
            ) for _ in range(depth)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransUNet(nn.Module):
    """
    TransUNet model
    Combines CNN encoder and Transformer in U-Net architecture
    """
    
    def __init__(self, img_size=256, patch_size=16, in_channels=1, out_channels=1, 
                 emb_size=256, num_heads=4, trans_depth=2):
        super().__init__()
        # Encoder (UNet style)
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)
        
        # Patch Embedding + Transformer
        self.patch_embed = PatchEmbedding(32, emb_size, patch_size, img_size//4)
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size//4//patch_size)**2, emb_size))
        self.transformer = TransformerEncoder(emb_size, num_heads, trans_depth)
        
        # Decoder (UNet style)
        self.up2 = nn.ConvTranspose2d(emb_size, 16, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(24, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU()
        )
        self.final = nn.Conv2d(8, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)  # (B, 16, H, W)
        p1 = self.pool1(e1)  # (B, 16, H/2, W/2)
        e2 = self.enc2(p1)   # (B, 32, H/2, W/2)
        p2 = self.pool2(e2)  # (B, 32, H/4, W/4)
        
        # Transformer
        patches = self.patch_embed(p2)  # (B, N, emb_size)
        patches = patches + self.pos_embed
        trans_out = self.transformer(patches)  # (B, N, emb_size)
        B, N, C = trans_out.shape
        h = w = int(N ** 0.5)
        trans_out = trans_out.transpose(1, 2).reshape(B, C, h, w)  # (B, emb_size, h, w)
        
        # Decoder
        up2 = self.up2(trans_out)  # (B, 16, H/2, W/2)
        if up2.shape[-2:] != e2.shape[-2:]:
            up2 = F.interpolate(up2, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        cat2 = torch.cat([up2, e2], dim=1)
        d2 = self.dec2(cat2)
        up1 = self.up1(d2)  # (B, 8, H, W)
        cat1 = torch.cat([up1, e1], dim=1)
        d1 = self.dec1(cat1)
        out = self.final(d1)
        return torch.sigmoid(out)
