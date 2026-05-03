"""
=============================================================================
Network Utilities
=============================================================================
Generic utilities for network initialization and optimization
=============================================================================
"""

import torch
import torch.nn as nn
from torch.nn import init


def get_norm_layer(norm_type='batch'):
    """
    Get normalization layer
    
    Args:
        norm_type: Type of normalization ('batch', 'instance', 'none')
    
    Returns:
        norm_layer: Normalization layer
    """
    if norm_type == 'batch':
        return nn.BatchNorm2d
    elif norm_type == 'instance':
        return nn.InstanceNorm2d
    elif norm_type == 'none':
        return lambda x: nn.Identity()
    else:
        raise NotImplementedError(f'Normalization type {norm_type} not implemented')


def init_weights(net, init_type='normal', gain=0.02):
    """
    Initialize network weights
    
    Args:
        net: Network
        init_type: Initialization type ('normal', 'xavier', 'kaiming', 'orthogonal')
        gain: Gain for initialization
    """
    def init_func(m):
        classname = m.__class__.__name__
        
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError(f'Initialization type {init_type} not implemented')
            
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)
    
    net.apply(init_func)


def init_net(net, init_type='normal', init_gain=0.02, device='cpu'):
    """
    Initialize network and move to device
    
    Args:
        net: Network
        init_type: Initialization type
        init_gain: Initialization gain
        device: Device
    
    Returns:
        net: Initialized network
    """
    init_weights(net, init_type, init_gain)
    net.to(device)
    return net


def get_scheduler(optimizer, policy='lambda', niter=100, niter_decay=100, 
                  lr_decay_iters=50, ml_decay_iters=50):
    """
    Get learning rate scheduler
    
    Args:
        optimizer: Optimizer
        policy: Scheduler policy ('lambda', 'step', 'plateau', 'cosine')
        niter: Number of iterations
        niter_decay: Number of iterations for decay
        lr_decay_iters: Learning rate decay iterations
        ml_decay_iters: Momentum decay iterations
    
    Returns:
        scheduler: Learning rate scheduler
    """
    if policy == 'lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 - niter) / float(niter_decay + 1)
            return lr_l
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_iters, gamma=0.1)
    elif policy == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, 
                                                                threshold=0.01, patience=5)
    elif policy == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=niter, eta_min=0)
    else:
        raise NotImplementedError(f'Learning rate scheduler {policy} not implemented')
    
    return scheduler


class Encoder(nn.Module):
    """Generic encoder module"""
    
    def __init__(self, in_channels, base_channels, num_stages, downsampling=True):
        super(Encoder, self).__init__()
        
        self.stages = nn.ModuleList()
        channels = in_channels
        
        for i in range(num_stages):
            out_channels = base_channels * (2 ** i)
            stage = nn.Sequential(
                nn.Conv2d(channels, out_channels, kernel_size=3, stride=2 if downsampling else 1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.stages.append(stage)
            channels = out_channels
    
    def forward(self, x):
        outputs = []
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs


class Decoder(nn.Module):
    """Generic decoder module with skip connections"""
    
    def __init__(self, in_channels, base_channels, num_stages, upsampling=True):
        super(Decoder, self).__init__()
        
        self.stages = nn.ModuleList()
        channels = in_channels
        
        for i in range(num_stages):
            out_channels = base_channels // (2 ** i)
            stage = nn.Sequential(
                nn.ConvTranspose2d(channels, out_channels, kernel_size=4, stride=2 if upsampling else 1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.stages.append(stage)
            channels = out_channels
    
    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return x
